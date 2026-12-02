// gpu P4（04-kernel-memory-optimization）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p01.mjs / gpu-p02.mjs（获奖级）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 0.8。
// R2 升级：渐变卡 + feDropShadow 软阴影、左名/右指标双栏、暖→冷 ramp、朱砂强调代价/陷阱、
//          sig-bar 生长条、缓动 SMIL 脉冲（calcMode spline）、设计化 callout 取代 monospace dump、图内文字讲人话。
// census：4.1 block0 sector 判定 / §3 饱和律 / §4 向量化 / §5 布局对齐 / §6 copy 时间；
//         4.2 block0 bank 映射 / §4 padding-swizzle / §6 放置三路；
//         4.3 block0 tiling 数据流 / block1 双缓冲时序 / §4 三级 ridge / §5 tile 预算；
//         4.4 block0 3-stage 流水 / §2 cp.async group / §3 TMA-mbarrier / §5 pipeline 交接。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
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

// 渐变 defs + 软阴影（沿 gpu-p01/p02 视觉语言）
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
// 纸面沉底 band（公式/合计）
const sunkBand = (x, y, w, h, lines, { size = 10, mono = true } = {}) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size, mono, weight: '650', color: 'var(--ink)' })));
  return out.join('');
};

// sector 条带：nSec 个 sector 框，每框 8 个 32-bit 字；wordCls(j, sec) 决定字的填充
const sectorStrip = (x, y, nSec, secW, gap, wordCls, { secLabel, wordH = 14 } = {}) => {
  const out = [];
  for (let s = 0; s < nSec; s++) {
    const sx = x + s * (secW + gap);
    out.push(`<g class="dia-node dia-node-cache"><rect x="${sx}" y="${y}" width="${secW}" height="${wordH + 14}" rx="6"/></g>`);
    const ww = (secW - 6) / 8;
    for (let j = 0; j < 8; j++) {
      out.push(`<rect class="${wordCls(j, s)}" x="${(sx + 3 + j * ww).toFixed(1)}" y="${y + 7}" width="${(ww - 1.2).toFixed(1)}" height="${wordH}" rx="1.5"/>`);
    }
    if (secLabel) out.push(cap(sx + secW / 2, y - 4, secLabel(s), { mono: true, size: 7.5, anchor: 'middle' }));
  }
  return out.join('');
};

/* ============================================================
 * 4.1 §2（block 0）— coalescing：distinct sector 判定
 * ============================================================ */
function coalescingSectors() {
  const UID = 'g4a';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, '一条 warp load 搬几个 32 B 块 = 32 个线程碰到几个不同的块（式 1）——按地址跨度估会两头错', { size: 12, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 36, 40, 648, 312, '#cbb98d'));

  // s=1：4 sector 全有用
  body.push(cap(52, 86, 's=1 连续', { mono: true, size: 10 }));
  body.push(sectorStrip(150, 64, 4, 112, 10, () => 'dia-mx-on', { secLabel: (s) => `sector ${s}` }));
  body.push(pathPulse('M 152 78 H 626', { dur: 1.6, delay: 0 }));
  body.push(cap(684, 82, '4 块', { mono: true, size: 9, anchor: 'end' }));
  body.push(cap(684, 96, 'η = 1', { mono: true, size: 9, anchor: 'end', color: 'var(--ink)' }));
  body.push(cap(150, 112, '搬 128 B 全部有用：32 线程 × 4 B 连成一片，正好覆盖 4 个 sector', { size: 9 }));

  // s=2：8 sector 半有用（示前两个 + ⋯）
  body.push(cap(52, 158, 's=2 隔字', { mono: true, size: 10 }));
  body.push(sectorStrip(150, 136, 2, 112, 10, (j) => (j % 2 === 0 ? 'dia-mx-on' : 'dia-mx-warm'), { secLabel: (s) => `sector ${s}` }));
  body.push(pathPulse('M 152 150 H 378', { dur: 1.4, delay: 0.5 }));
  body.push(cap(398, 158, '⋯', { size: 12 }));
  body.push(cap(430, 158, '8 块 · 搬 256 B · η = 1/2（浅色字 = 搬来但用不上）', { size: 9.5 }));
  body.push(cap(150, 184, 'lane i 读字 2i，每 sector 8 个字只有 4 个有用——与 BP「stride of 2 → 50%」逐字对上', { size: 9 }));

  // s=16：32 distinct sector，每 lane 独占（示前 8 个）
  body.push(cap(52, 230, 's=16', { mono: true, size: 10 }));
  body.push(cap(52, 244, '64 B stride', { mono: true, size: 8 }));
  body.push(sectorStrip(150, 208, 8, 52, 8, (j) => (j === 0 ? 'dia-mx-on' : 'dia-mx-off'), { secLabel: (s) => `${2 * s}`, wordH: 12 }));
  body.push(pathPulse('M 152 222 H 618', { dur: 1.8, delay: 1.0 }));
  body.push(cap(632, 226, '⋯', { size: 12 }));
  body.push(cap(684, 222, '32 块', { mono: true, size: 9, anchor: 'end' }));
  body.push(cap(684, 236, 'η = 1/8', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(150, 252, '每 lane 独占一个 sector：编号 0, 2, 4, …, 62 共 32 个 · 搬 1024 B 只有 128 B 有用', { size: 9 }));
  body.push(cap(52, 274, '跨度 = 64×31 + 4 = 1988 B，⌈1988/32⌉ = 63 ≠ 32——跨度把地址间的空洞也算成流量，高估近 2 倍', { size: 10, color: 'var(--seal-deep)', weight: '650' }));

  // misaligned：连续 128 B 但基址偏移 4 B → 5 sector
  body.push(cap(52, 318, 'misaligned', { mono: true, size: 9.5 }));
  body.push(cap(52, 332, '基址偏移 4 B', { size: 8 }));
  body.push(sectorStrip(150, 296, 5, 96, 8, (j, s) => {
    if (s === 0) return j === 0 ? 'dia-mx-warm' : 'dia-mx-on';
    if (s === 4) return j === 0 ? 'dia-mx-on' : 'dia-mx-warm';
    return 'dia-mx-on';
  }, { secLabel: (s) => `sector ${s}` }));
  body.push(pathPulse('M 152 310 H 658', { dur: 1.6, delay: 1.5 }));
  body.push(cap(150, 344, '区间 [4,132) 跨 sector 0–4 共 5 个；⌈128/32⌉ = 4 漏掉首尾残块——低估；η = 128/160 = 0.8', { size: 9 }));

  body.push(sealCallout(36, 356, 648, 44, [
    '两条不变量（BP 逐字）：只请求 sector 内部分字仍搬整块；lane 顺序任意置换，transaction 数不变',
    '跨度公式只在对齐基址 + stride ≤ 8 字的稠密访问下恰好成立；line 128 B 只是 tag 粒度，不参与流量计算（2.2 §3）',
  ]));

  return scene(720, 412, body, { label: 'coalescing 判定：stride-1 触及 4 个 sector 全有用，stride-2 触及 8 个半有用，stride-16 触及 32 个 distinct sector 而跨度公式给 63；misaligned 连续 128 B 跨 5 个 sector 而跨度公式给 4' }).svg();
}

/* ============================================================
 * 4.1 §3（afterHeading）— stride 饱和律 η = 1/min(s, 8)
 * ============================================================ */
function strideSaturation() {
  const UID = 'g4b';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['mech', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, 'stride 饱和律：η = 1/min(s, 8)（式 2）——地板来自 32 条 lane，不来自 stride；无界 1/s 在 s ≥ 8 处错', { size: 12, color: 'var(--ink-soft)' }));

  // 左：有效有用带宽条（η·BW）
  body.push(cap(52, 60, '有效有用带宽 η·BW（对齐 fp32 warp load，有用恒 128 B）', { size: 9.5 }));
  const rows = [['s=1', 3352, 'soft'], ['s=2', 1676, 'warm'], ['s=4', 838, 'warm'], ['s=8', 419, 'seal'], ['s=16', 419, 'seal']];
  rows.forEach(([lab, v, tone], i) => {
    const y = 72 + i * 32;
    body.push(cap(170, y + 13, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="180" y="${y}" width="${(v * 0.125).toFixed(1)}" height="18" rx="3"/>`);
    body.push(cap(180 + v * 0.125 + 8, y + 13, `${v} GB/s`, { mono: true, size: 9 }));
  });
  body.push(`<line class="dia-edge dash" x1="232.4" y1="66" x2="232.4" y2="230"/>`);
  body.push(cap(232, 246, '32-sector 地板 419 GB/s', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 右：饱和机制
  body.push(gradCard(UID, 'mech', 452, 96, 232, 176, '#aebcd2'));
  body.push(cap(470, 116, 's ≥ 8：字节 stride 4s ≥ 32 B', { size: 9.5, weight: '650', color: 'var(--ink)' }));
  body.push(cap(470, 132, '→ 每 lane 独占一个 sector', { size: 9.5 }));
  body.push(sectorStrip(470, 144, 4, 44, 8, (j) => (j === 0 ? 'dia-mx-on' : 'dia-mx-off'), { wordH: 12 }));
  body.push(pathPulse('M 472 156 H 668', { dur: 1.6, delay: 0.8 }));
  body.push(cap(470, 188, 'sector 数被 warp 的 32 条 lane 封顶', { size: 9 }));
  body.push(cap(470, 206, 's=8 与 s=16 同价：饱和区内调 stride', { size: 9 }));
  body.push(cap(470, 220, '带宽不再降，改了没有收益', { size: 9 }));
  body.push(cap(470, 242, '想提带宽只能改访问模式：', { size: 9.5, weight: '650', color: 'var(--ink)' }));
  body.push(cap(470, 258, 'SoA 布局（§5）/ shared 重排（4.2）', { size: 9 }));

  body.push(cap(52, 284, '一般元素宽度形：η = 1/min(s, 32/bytes)——饱和点 s·bytes = 32；fp64 在 s=4 饱和：s=2 → 1/2，s=4 与 8 都给 1/4', { mono: true, size: 10 }));
  body.push(sealCallout(36, 296, 648, 44, [
    's=16 按无界 1/s 估 209.5 GB/s，实际地板 419——低估 2 倍，反过来会高估「stride 16 改 8」的收益（两者同价）',
    '全数字（对齐 fp32）：s=1 → 4 块/128 B，2 → 8/256，4 → 16/512，8 → 32/1024，16 → 32/1024——流量封在 1024 B',
  ]));

  return scene(720, 352, body, { label: 'stride 饱和律：有效有用带宽从 s=1 的 3352 GB/s 按 stride 倒数下降，s=8 起饱和在 419 GB/s 地板；字节 stride 达到 32 B 后每 lane 独占一个 sector，sector 数被 32 条 lane 封顶' }).svg();
}

/* ============================================================
 * 4.1 §4（afterHeading）— 向量化：省指令不省 sector
 * ============================================================ */
function vectorLoad() {
  const UID = 'g4i';
  const body = [];
  body.push(gradDefs(UID, [['scalar', '#f7edde', '#f0e1c8'], ['vec', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '向量化（float4 / ld.global.v4）：一条指令搬 16 B——省指令与 request，不省 sector 流量', { size: 12, color: 'var(--ink-soft)' }));

  // 左：标量 4 条
  body.push(gradCard(UID, 'scalar', 36, 48, 316, 120, '#cbb98d'));
  body.push(cap(52, 70, '标量：每线程 4 条 4 B load', { size: 10.5, weight: '650' }));
  for (let i = 0; i < 4; i++) {
    const x = 52 + i * 72;
    body.push(`<g class="dia-node dia-node-data"><rect x="${x}" y="82" width="64" height="26" rx="6"/></g>`);
    body.push(cap(x + 32, 99, `ld ${i + 1}`, { mono: true, size: 9, anchor: 'middle' }));
  }
  body.push(cap(52, 130, '4 条指令 → 4 个 request', { mono: true, size: 9.5 }));
  body.push(cap(52, 150, '每 request 携带 128 B', { size: 9, color: 'var(--ink-faint)' }));

  // 右：float4 1 条
  body.push(gradCard(UID, 'vec', 368, 48, 316, 120, '#a9bfa9'));
  body.push(cap(384, 70, 'float4：每线程 1 条 16 B load', { size: 10.5, weight: '650' }));
  body.push(`<g class="dia-node dia-node-norm"><rect x="384" y="82" width="284" height="26" rx="6"/></g>`);
  body.push(cap(526, 99, 'ld.global.v4.f32（128-bit）', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(384, 130, '1 条指令 → 1 个 request', { mono: true, size: 9.5 }));
  body.push(cap(384, 150, '每 request 携带 512 B', { size: 9, color: 'var(--ink-faint)' }));

  // 共同 sector 条带：两边都 16 sector
  body.push(cap(36, 196, '搬到的是同一批数据：warp 有用 512 B，两边都触及 16 个 sector（流量相等）', { size: 9.5 }));
  body.push(sectorStrip(36, 208, 16, 38, 2.5, () => 'dia-mx-on', { wordH: 12 }));
  body.push(pathPulse('M 38 220 H 682', { dur: 2.0, delay: 0.3 }));

  // 双栏指标表
  body.push(gradCard(UID, 'panel', 36, 248, 648, 78, '#c6c0af'));
  const cols = [['每线程 load 指令', '4', '1'], ['每 warp request', '4', '1'], ['每 warp sector', '16', '16'], ['Sectors/Req', '4', '16']];
  cols.forEach(([lab, a, b], i) => {
    const x = 52 + i * 160;
    body.push(cap(x, 270, lab, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(x, 292, `标量 ${a}`, { mono: true, size: 9.5 }));
    body.push(cap(x, 310, `float4 ${b}`, { mono: true, size: 9.5, color: i === 2 ? 'var(--ink)' : 'var(--seal-deep)' }));
  });

  body.push(sealCallout(36, 338, 648, 44, [
    '128-bit 是上限（.v4 .f64 不允许）；16 B 访问必须 16 B 自然对齐，违反是未定义行为——不是「慢一点」',
    'Sectors/Req 最优值随宽度变：32-bit 4 / 64-bit 8 / 128-bit 16，float4 的 16 不是 uncoalesced',
  ]));

  return scene(720, 394, body, { label: '向量化对比：标量每线程 4 条 4 B load 产生 4 个 request，float4 每线程 1 条 16 B load 产生 1 个 request，两边 warp 都触及 16 个 sector 流量相等；指令与 request 省 4 倍，sector 不变' }).svg();
}

/* ============================================================
 * 4.1 §5（afterHeading）— AoS vs SoA 与 misaligned 两层代价
 * ============================================================ */
function layoutAlign() {
  const UID = 'g4j';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '布局决定 stride：warp 跨对象取单字段，AoS 散、SoA 连——差 4 倍有效带宽', { size: 12, color: 'var(--ink-soft)' }));

  // 左：AoS
  body.push(gradCard(UID, 'bad', 36, 48, 316, 150, '#cf9d92'));
  body.push(cap(52, 70, 'AoS：struct {x,y,z,w} 排成数组', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  for (let r = 0; r < 3; r++) {
    const y = 82 + r * 24;
    for (let c = 0; c < 4; c++) {
      const x = 52 + c * 34;
      body.push(`<rect class="${c === 0 ? 'dia-mx-hot' : 'dia-mx-off'}" x="${x}" y="${y}" width="30" height="18" rx="3"/>`);
      body.push(cap(x + 15, y + 13, ['x', 'y', 'z', 'w'][c], { mono: true, size: 8, anchor: 'middle', color: c === 0 ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    }
    body.push(cap(196, y + 13, `对象 ${r}`, { size: 8, color: 'var(--ink-faint)' }));
  }
  body.push(cap(52, 168, '只读 x：字节 stride 16（s=4）→ 16 块', { size: 9 }));
  body.push(cap(52, 186, 'η = 1/4 · 838 GB/s', { mono: true, size: 10, weight: '650', color: 'var(--seal-deep)' }));

  // 右：SoA
  body.push(gradCard(UID, 'ok', 368, 48, 316, 150, '#a9bfa9'));
  body.push(cap(384, 70, 'SoA：x 字段单独存一个数组', { size: 10, weight: '650' }));
  for (let c = 0; c < 8; c++) {
    const x = 384 + c * 34;
    body.push(`<rect class="dia-mx-on" x="${x}" y="82" width="30" height="18" rx="3"/>`);
    body.push(cap(x + 15, 95, 'x', { mono: true, size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  }
  body.push(cap(384, 122, 'x 数组连续，stride 1（s=1）→ 4 块', { size: 9 }));
  body.push(cap(384, 168, 'η = 1 · 3352 GB/s', { mono: true, size: 10, weight: '650', color: 'var(--ink)' }));
  body.push(cap(384, 186, '整对象消费时 AoS 等价 float4，η 也 = 1', { size: 8.5, color: 'var(--ink-faint)' }));

  // misaligned 两层
  body.push(cap(36, 226, 'misaligned 的两层代价，正确性与性能分开看：', { size: 10, weight: '650' }));
  body.push(gradCard(UID, 'panel', 36, 238, 316, 70, '#c6c0af'));
  body.push(cap(52, 260, '自然对齐违反 = 正确性问题', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 278, 'float4 地址不是 16 的倍数 → 未定义行为', { size: 9 }));
  body.push(cap(52, 294, '可能静默读错数据、可能 fault', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'panel', 368, 238, 316, 70, '#c6c0af'));
  body.push(cap(384, 260, '32 B 对齐缺失 = 性能问题', { size: 9.5, weight: '650' }));
  body.push(cap(384, 278, '连续 fp32 偏移 4 B → 5 块，η = 0.8', { size: 9 }));
  body.push(cap(384, 294, 'V100 790 → 632 GB/s；float4 偏移 16 B → η ≈ 0.94', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 320, 648, 44, [
    '坑：把带字节偏移的指针 reinterpret_cast 成 float4* 再解引用——自然对齐违反是未定义行为，不是慢一点',
    '规避：向量化前验偏移是 16 的倍数；cudaMalloc 基址 ≥256 B 对齐，2D 数组用 cudaMallocPitch 把行距 pad 对齐',
  ]));

  return scene(720, 376, body, { label: 'AoS 与 SoA 布局对比：warp 跨对象读 x 字段，AoS 字节 stride 16 触及 16 块 η=1/4 得 838 GB/s，SoA stride 1 触及 4 块 η=1 得 3352 GB/s；misaligned 分自然对齐违反（未定义行为）与 32 B 对齐缺失（5 块 η=0.8）两层' }).svg();
}

/* ============================================================
 * 4.1 §6（afterHeading）— strideCopy 时间 + Nsight 两代指标
 * ============================================================ */
function copyTime() {
  const UID = 'g4k';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['mech', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, 'strideCopy 教学 kernel：有用流量恒 128 MiB，时间随浪费字节涨——8 倍差全由 sector 浪费支付', { size: 12, color: 'var(--ink-soft)' }));

  // 左：时间条
  body.push(cap(52, 60, 'copy 时间 t = 2·n_vec·bytes/(η·BW)（式 3）', { size: 9.5 }));
  const rows = [['s=1', 40.04, 'soft', '128 MiB'], ['s=2', 80.08, 'warm', '256 MiB'], ['s=4', 160.16, 'warm', '512 MiB'], ['s=8', 320.33, 'seal', '1024 MiB'], ['s=16', 320.33, 'seal', '1024 MiB']];
  rows.forEach(([lab, v, tone, flow], i) => {
    const y = 72 + i * 30;
    body.push(cap(150, y + 13, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="160" y="${y}" width="${(v * 0.6).toFixed(1)}" height="18" rx="3"/>`);
    body.push(cap(160 + v * 0.6 + 8, y + 13, `${v} μs · ${flow}`, { mono: true, size: 8.5 }));
  });
  body.push(cap(52, 236, 's 1→8 每翻倍时间翻倍；s 8→16 时间不变（饱和）', { size: 9, color: 'var(--ink-faint)' }));

  // 右：Nsight 两代指标
  body.push(gradCard(UID, 'mech', 470, 56, 214, 176, '#aebcd2'));
  body.push(cap(488, 78, 'Nsight 两代指标，同一个计算', { size: 9.5, weight: '650', color: 'var(--ink)' }));
  body.push(cap(488, 100, 'legacy：Load/Store Efficiency', { mono: true, size: 8.5 }));
  body.push(cap(488, 116, '= 请求带宽 ÷ 实际带宽 = η', { size: 9 }));
  body.push(cap(488, 132, 's=2 → 50%', { mono: true, size: 9 }));
  body.push(cap(488, 156, '现行：Sectors/Req', { mono: true, size: 8.5 }));
  body.push(cap(488, 172, 'fp32 最优 4；s=2 → 8；s≥8 → 32', { size: 9 }));
  body.push(cap(488, 192, 'achieved/ideal/excessive：', { size: 9 }));
  body.push(cap(488, 208, 's=2 → 8 / 4 / 4', { mono: true, size: 9 }));

  body.push(sealCallout(36, 248, 648, 44, [
    'Sectors/Req 大于 4 不等于 uncoalesced——最优值随访问宽度变（4/8/16），float4 的 16 是最优',
    '全 32 lane 活跃、同宽度下 legacy efficiency = 最优 Sectors/Req ÷ 实际 Sectors/Req（s=2：4/8 = 1/2）',
  ]));

  return scene(720, 304, body, { label: 'strideCopy 时间条：s=1 40.04 μs 到 s=8 与 s=16 同 320.33 μs，有用流量恒 128 MiB 实际流量随 η 倒数涨；右侧 Nsight legacy efficiency 与现行 Sectors/Req 是同一计算的两种表述' }).svg();
}

/* ============================================================
 * 4.2 §2（block 0）— bank 映射与冲突判定
 * ============================================================ */
function bankConflict() {
  const UID = 'g4c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 24, '32 个 bank × 4 B：bank = ⌊a/4⌋ mod 32——k 路冲突串行 k 拍（k = max u_b），同址 broadcast 例外', { size: 12, color: 'var(--ink-soft)' }));

  // 字 → bank 映射条（w0..w31 → bank 0..31）
  body.push(gradCard(UID, 'panel', 36, 40, 648, 76, '#cbb98d'));
  for (let j = 0; j < 32; j++) {
    const x = 52 + j * 19;
    if (j % 4 === 0) body.push(cap(x + 8, 58, `w${j}`, { mono: true, size: 7, anchor: 'middle' }));
    body.push(`<g class="dia-node dia-node-data"><rect x="${x}" y="64" width="16" height="24" rx="3"/></g>`);
    body.push(cap(x + 8, 80, String(j), { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink)' }));
  }
  body.push(pathPulse('M 54 76 H 658', { dur: 2.0, delay: 0 }));
  body.push(cap(52, 108, '字 0–31 落 bank 0–31，字 32 回 bank 0——每 128 B 一个循环；无冲突时 32 bank 并行，一拍服务整 warp = 128 B/cycle', { size: 9 }));

  // 四个判定案例
  const cases = [
    ['c0', 36, 'stride-1', '32 bank 各 1 字 · k=1', 'norm', '128 B/cycle'],
    ['c1', 200, 'stride-32 列访问', '全落同一 bank · k=32', 'attn', '4 B/cycle'],
    ['c2', 364, '同址 broadcast', '同一字一拍送全部 lane', 'norm', '一拍（multicast）'],
    ['c3', 528, '字 0 + 字 32', '同 bank 不同址 · k=2', 'op', '64 B/cycle'],
  ];
  cases.forEach(([id, x, title, sub, role, bw]) => {
    const n = node({ id, x, y: 130, w: 150, h: 60, role, title, sub, titleSize: 11, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(x + 75, 208, bw, { mono: true, size: 9, anchor: 'middle', color: id === 'c1' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(sealCallout(36, 222, 648, 26, [
    'stride-32：4 B/cycle @1.83 GHz = 7.3 GB/s < HBM 每 SM 份额 25.4 GB/s（3352/132）——搬进 shared 不等于变快',
  ], { size: 10 }));

  body.push(cap(52, 274, '冲突判定（命题 1）：u_b = bank b 内被请求的 distinct 字数（同址计 1），k = max u_b；硬件拆成 k 个无冲突子请求、每请求一拍', { size: 9.5 }));
  body.push(cap(52, 292, '64-bit：double 连续 k=2 但 256 B/2 拍 = 128 B/cycle 峰值，不是冲突损失——冲突看 k 相对「有用字节 ÷ 128 B」下界多出几倍', { size: 9.5 }));
  body.push(cap(52, 310, '两套粒度：同一个 stride-16，global 饱和 η=1/8（32 sector 地板），shared k=16（16 路冲突、8 B/cycle = 14.6 GB/s）——勿互搬直觉', { size: 9.5 }));
  body.push(cap(52, 328, 'k 算吞吐（每周期搬多少），29 cycles 算延迟（一次访问等多久），两者分开；NCU wavefronts/requests = 平均 k', { size: 9.5 }));

  return scene(720, 344, body, { label: 'bank 映射与冲突判定：字地址除 4 模 32 得 bank 号，每 128 B 一个循环；stride-1 无冲突 128 B 每周期，stride-32 全落一 bank 串行 32 拍只有 4 B 每周期，同址 broadcast 一拍，同 bank 不同址仍冲突' }).svg();
}

/* ============================================================
 * 4.2 §4（afterHeading）— padding vs swizzle：两条消冲突路
 * ============================================================ */
function paddingSwizzle() {
  const UID = 'g4d';
  const body = [];
  body.push(gradDefs(UID, [['pad', '#f7edde', '#f0e1c8'], ['swz', '#ecf0f6', '#dfe4ee'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '消冲突两条路：padding 改行距（gcd 定律）、swizzle 置换行内（异或双射）——向量化路径必须保 16 B 对齐', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 52, 'k = gcd(s, 32)（式 3）：s=1→1、2→2、16→16、32→32；列访问 stride = tile 宽 w——shared 没有饱和地板，只有数论结构', { mono: true, size: 10 }));

  // 左：padding
  body.push(zone({ x: 36, y: 68, w: 316, h: 228, label: 'padding：+1 列（标量路径）' }));
  body.push(cap(52, 104, 'tile[32][33]：stride 32→33，gcd(33,32)=1 → k=1', { mono: true, size: 9 }));
  for (let r = 0; r < 4; r++) {
    for (let c = 0; c < 8; c++) {
      const x = 52 + c * 28 + r * 4, y = 116 + r * 22;
      const hot = c === 2;
      body.push(`<rect class="${hot ? 'dia-mx-hot' : 'dia-mx-off'}" x="${x}" y="${y}" width="26" height="16" rx="3"/>`);
      body.push(cap(x + 13, y + 12, String((r * 33 + c) % 32), { mono: true, size: 7.5, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    }
  }
  body.push(cap(292, 158, '← 列访问', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 214, '列访问 bank 号 = (tx+ty) mod 32 取遍 32 bank ≡ unit stride', { size: 8.5 }));
  body.push(cap(52, 234, '代价：容量 +3.125%（4096→4224 B）；行距 132 B 破坏 16 B 对齐', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 252, 'p=2 反例：gcd(34,32)=2 仍 2 路——有效条件 gcd(w+p,32)=1', { size: 8.5 }));
  body.push(cap(52, 270, 'float4/ldmatrix 路径失效（自然对齐违反 = 未定义行为，4.1 §4）', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：swizzle
  body.push(zone({ x: 368, y: 68, w: 316, h: 228, label: 'swizzle：Swizzle<3,4,3>（向量化/MMA 路径）' }));
  body.push(cap(384, 104, 'off_sw = off ⊕ ((off≫7) mod 8)·16（式 4）', { mono: true, size: 9 }));
  body.push(cap(384, 120, '行号 XOR 进 16 B chunk 号：第 r 行数据落 chunk r', { size: 8.5 }));
  for (let r = 0; r < 8; r++) {
    for (let c = 0; c < 8; c++) {
      const x = 384 + c * 28, y = 130 + r * 15;
      body.push(`<rect class="${c === r ? 'dia-mx-hot' : 'dia-mx-off'}" x="${x}" y="${y}" width="26" height="13" rx="2"/>`);
    }
  }
  body.push(cap(620, 188, '← 8 行散到', { size: 8.5 }));
  body.push(cap(620, 202, '8 个 chunk', { size: 8.5 }));
  body.push(cap(384, 262, '8 行 × 4 字覆盖 32 bank 各 1 字：ldmatrix k=8→1（8 倍服务周期差）', { size: 8.5 }));
  body.push(cap(384, 280, '双射且对合：施加两次还原；保 128 B line 归属与 16 B 对齐', { size: 8.5 }));

  // transpose 对比条
  body.push(cap(52, 316, '教学 transpose（32×32 tile、32 warps）每 tile shared 服务周期（行写 k=1 + 列读 k）：', { size: 9.5 }));
  body.push(cap(240, 338, 'naive [32][32]', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0" x="250" y="326" width="316.8" height="16" rx="3"/>`);
  body.push(cap(575, 338, '1056 周期 · 577.0 ns', { mono: true, size: 9 }));
  body.push(cap(240, 364, 'padded [32][33]', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-ink sig-bar" style="--i:0.2" x="250" y="352" width="19.2" height="16" rx="3"/>`);
  body.push(cap(278, 364, '64 周期 · 34.97 ns——16.5×（列读 4 对 128 B/cycle）', { mono: true, size: 9 }));

  body.push(cap(52, 390, 'BP 官方三级锚（V100）：12.8 → 140.2 → 199.4 GB/s = global 合并 10.95× + padding 1.42×；官方例冲突在列写侧、transpose 在列读侧，同一个计算', { size: 9 }));
  body.push(cap(52, 408, 'TMA 硬件 swizzle：tensor-map 带 32/64/96/128 B 模式，硬件直接按 swizzle 布局写 shared（4.4）；CUTLASS swizzle layout 逐行讲解归 5.2', { size: 9.5 }));

  return scene(720, 426, body, { label: 'padding 与 swizzle 两条消冲突路：padding 加一列使 stride 33 与 32 互素，列访问跨 bank 无冲突但破坏 16 B 对齐；swizzle 行号异或进 chunk 号，双射对合保对齐，ldmatrix 冲突从 8 路降到 1；transpose 每 tile 1056 对 64 周期' }).svg();
}

/* ============================================================
 * 4.2 §6（afterHeading）— 放置三路：register / shuffle / shared
 * ============================================================ */
function placementPaths() {
  const UID = 'g4l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['reg', '#f7edde', '#f0e1c8'], ['shf', '#ecf2ec', '#dfe9df'], ['shd', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '数据放哪：线程私有走 register、warp 内交换走 shuffle、block 共享走 shared——冲突是访问模式的属性，可消除', { size: 12, color: 'var(--ink-soft)' }));

  // 三路卡
  const paths = [
    ['reg', 36, 'register', '线程私有热数据', '无 load 延迟 · 无用户可见冲突', '容量按线程切死（上限 255）', '#cbb98d'],
    ['shf', 250, 'warp shuffle', 'warp 内交换', 'register 直换 · 免 shared 免冲突', '不占 shared 容量（5.1）', '#a9bfa9'],
    ['shd', 464, 'shared', 'block 共享数据', '一份服务全 block · 228 KB/SM', '29 cycles 延迟 + 冲突风险', '#aebcd2'],
  ];
  paths.forEach(([g, x, title, use, pro, con, stroke]) => {
    body.push(gradCard(UID, g, x, 48, 200, 116, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="72" font-size="13">${title}</text>`);
    body.push(cap(x + 16, 92, use, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(x + 16, 116, pro, { size: 8.8 }));
    body.push(cap(x + 16, 136, con, { size: 8.8, color: g === 'shd' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(x + 16, 154, g === 'shd' ? '命题 2/3 给消除工具' : '', { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // 副本对比
  body.push(gradCard(UID, 'panel', 36, 180, 648, 66, '#c6c0af'));
  body.push(cap(52, 202, '32 线程各需同一份 128 B 片段：', { size: 9.5, weight: '650' }));
  body.push(cap(52, 224, 'register 要 32 份副本共 4 KB', { mono: true, size: 9.5 }));
  body.push(cap(360, 224, 'shared 一份 128 B + 每次访问 29 cycles', { mono: true, size: 9.5 }));
  body.push(cap(52, 240, 'wgmma 让 B 操作数从 shared 直喂 Tensor Core、跳过 register 中转（1.3），swizzle 布局是无冲突前提', { size: 8.8, color: 'var(--ink-faint)' }));

  // 决策表
  body.push(cap(36, 274, '决策表（冲突维度并入 2.3 §7 放置链）：', { size: 9.5, weight: '650' }));
  const dec = [
    ['线程私有热数据', 'register', '无 load 延迟；占 R_th 预算'],
    ['warp 内交换', 'shuffle', '免 shared、免冲突'],
    ['block 共享、标量访问', 'shared + padding', 'k=1，容量 +3.125%'],
    ['block 共享、向量化/MMA', 'shared + swizzle', 'k=1，保 16 B 对齐'],
  ];
  dec.forEach(([a, b, c], i) => {
    const y = 292 + i * 20;
    body.push(cap(52, y, a, { size: 9 }));
    body.push(cap(280, y, b, { mono: true, size: 9, color: 'var(--ink)' }));
    body.push(cap(470, y, c, { size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(sealCallout(36, 378, 648, 26, [
    '冲突不是 shared 的固有属性，是访问模式的属性——标量用 padding、向量化/MMA 用 swizzle，都能把 k 降到 1',
  ], { size: 9.5 }));

  return scene(720, 416, body, { label: '放置三路：register 线程私有无 load 延迟但容量按线程切死，warp shuffle 免 shared 免冲突，shared 一份服务全 block 但有 29 cycles 延迟与可消除的冲突；32 线程同一份 128 B 片段 register 需 4 KB 副本 shared 只需一份' }).svg();
}

/* ============================================================
 * 4.3 §3（block 0）— GEMM tiling 数据流：global→shared→register
 * ============================================================ */
function gemmTiling() {
  const UID = 'g4e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['hbm', '#e9edf2', '#d9e1ea'], ['shd', '#f5efe2', '#ece0c8'], ['reg', '#f7edde', '#f0e1c8'], ['mma', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'GEMM tiling：一次装载服务整个 tile 的消费——复用因子 1 → O(T)，强度 0.5 → 64 FLOP/byte（bf16，T_tile=128）', { size: 12, color: 'var(--ink-soft)' }));

  const hbm = node({ id: 'hbm', x: 36, y: 64, w: 110, h: 64, role: 'data', title: 'HBM', sub: 'A/B 矩阵', titleSize: 13, subSize: 9 });
  nodes.push(hbm); body.push(hbm.svg);
  body.push(zone({ x: 184, y: 48, w: 182, h: 124, label: 'shared（每 K 步 16 KB）' }));
  const at = node({ id: 'at', x: 196, y: 74, w: 158, h: 40, role: 'cache', title: 'A tile 128×32', sub: 'HBM 读一次', titleSize: 11, subSize: 8 });
  const bt = node({ id: 'bt', x: 196, y: 122, w: 158, h: 40, role: 'cache', title: 'B tile 32×128', sub: 'HBM 读一次', titleSize: 11, subSize: 8 });
  const reg = node({ id: 'reg', x: 420, y: 64, w: 150, h: 64, role: 'proj', title: 'register fragment', sub: '每线程 8 A 值 + 8 B 值', titleSize: 11.5, subSize: 8.5 });
  const mma = node({ id: 'mma', x: 610, y: 64, w: 74, h: 64, role: 'attn', title: 'MMA', sub: '外积', titleSize: 12, subSize: 8 });
  const ct = node({ id: 'ct', x: 420, y: 180, w: 150, h: 52, role: 'attn', title: 'C tile 128×128', sub: '64 fp32 累加器/线程', titleSize: 11.5, subSize: 8 });
  const wb = node({ id: 'wb', x: 610, y: 180, w: 74, h: 52, role: 'plain', title: '写 HBM', sub: '末步一次', titleSize: 9.5, subSize: 7.5 });
  nodes.push(at, bt, reg, mma, ct, wb);
  body.push(at.svg, bt.svg, reg.svg, mma.svg, ct.svg, wb.svg);

  body.push(edge(hbm, at, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(at.left[0], at.left[1], 1, 0));
  body.push(edge(hbm, bt, { nodes, portFrom: hbm.right, portTo: bt.left, pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(bt.left[0], bt.left[1], 1, 0));
  body.push(edge(at, reg, { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(edge(bt, reg, { nodes, portFrom: bt.right, portTo: reg.left, pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'd' }));
  body.push(arrowHead(reg.left[0], reg.left[1], 1, 0));
  body.push(edge(reg, mma, { nodes, pulse: true, dur: 1.1, delay: 1.2, uid: UID, eid: 'e' }));
  body.push(arrowHead(mma.left[0], mma.left[1], 1, 0));
  body.push(edge(mma, ct, { nodes, portFrom: mma.bottom, portTo: ct.top, pulse: true, dur: 1.2, delay: 1.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(ct.top[0], ct.top[1], 0, 1));
  body.push(edge(ct, wb, { nodes, pulse: true, dur: 1.1, delay: 2.0, uid: UID, eid: 'g' }));
  body.push(arrowHead(wb.left[0], wb.left[1], 1, 0));

  body.push(cap(184, 190, 'A 每元素被 T_N = 128 个输出消费', { size: 8.5 }));
  body.push(cap(184, 204, 'B 每元素被 T_M = 128 个输出消费', { size: 8.5 }));
  body.push(cap(684, 152, 'K 方向累加', { size: 8.5, anchor: 'end' }));
  body.push(cap(52, 244, 'K/T_K = 128 步：每步装载 (T_M+T_N)·T_K 元素、计算 2·T_M·T_N·T_K FLOPs；C 累加器全程驻留 register，末步写回一次', { size: 9 }));

  body.push(sunkBand(36, 254, 648, 26, ['I_blk = 2·T_M·T_N/((T_M+T_N)·bytes) = T_tile/bytes（式 2，方阵 tile）；T_K 约去——强度与 K、T_K 无关'], { size: 9.5 }));
  body.push(cap(170, 304, 'naive', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="180" y="292" width="2.5" height="16" rx="1"/>`);
  body.push(cap(190, 304, '0.5 FLOP/byte · 274.88 GB · 82.00 ms（O(1) 复用，结构性 memory-bound）', { mono: true, size: 9 }));
  body.push(cap(170, 330, 'tiled 128', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0.3" x="180" y="318" width="320" height="16" rx="3"/>`);
  body.push(cap(508, 330, 'I=64 · 2.147 GB · 640.7 μs · 128×', { mono: true, size: 9 }));

  body.push(cap(52, 354, 'ridge R ≈ 295：I=64 仍 memory-bound（per-block、无 L2 复用）；达 ridge 需 T_tile ≥ 590 超预算——真实 GEMM 靠 L2 跨 block 复用进 compute-bound（5.2）', { size: 9 }));
  body.push(cap(52, 372, '总流量（式 3）= MNK(1/T_M + 1/T_N)·bytes：4096³ × (2/128) × 2 = 2.147 GB；C 写回 33.55 MB 占 1.56%，低阶项', { mono: true, size: 9.5 }));
  body.push(sealCallout(36, 382, 648, 26, [
    'BP 逐字：收益来自避免冗余搬运（复用），不是来自合并——coalescing 治「一次搬运浪费几个 sector」，tiling 治「同一数据搬几次」，两项正交',
  ], { size: 9 }));

  return scene(720, 420, body, { label: 'GEMM tiling 数据流：HBM 的 A/B tile 每 K 步读一次进 shared，A 每元素被 128 个输出消费，经寄存器 fragment 喂 MMA 外积，C 累加器驻留 128 步末步写回；强度从 naive 0.5 抬到 64 FLOP/byte，流量 274.88 GB 降到 2.147 GB' }).svg();
}

/* ============================================================
 * 4.3 §4（afterHeading）— 三级层级：瓶颈逐级上移
 * ============================================================ */
function levelRidges() {
  const UID = 'g4m';
  const body = [];
  body.push(gradDefs(UID, [['l0', '#e9edf2', '#d9e1ea'], ['l1', '#f5efe2', '#ece0c8'], ['l2', '#f7edde', '#f0e1c8'], ['l3', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '三级层级：数据每往上搬一层，带宽需求放大一次——瓶颈从 HBM 移到 shared，没有消失只是换了地址', { size: 12, color: 'var(--ink-soft)' }));

  // 三级卡（暖→冷 ramp，左名/右指标）
  const tiers = [
    ['l0', 52, 'HBM → shared', '每 k 步 512 B', '复用 A×128 B×128', '强度 64', 'ridge 295', '紧（待 L2 补）', '#9fb0c6'],
    ['l1', 130, 'shared → register', '每 k 步 8192 B', '相对 HBM 放大 16×', '强度 4–14.2', 'ridge 29.6', '紧', '#cbb98d'],
    ['l2', 208, 'register → MMA', '执行管线内读出', '指令内 A×8 B×16', '强度 —', 'ridge 1.85', '宽裕', '#c6c0af'],
  ];
  tiers.forEach(([g, y, name, flow, reuse, inten, ridge, verdict, stroke]) => {
    body.push(gradCard(UID, g, 36, y, 648, 64, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 26}" font-size="12.5">${name}</text>`);
    body.push(cap(52, y + 46, flow, { mono: true, size: 9 }));
    body.push(cap(250, y + 26, reuse, { size: 9.5 }));
    body.push(cap(250, y + 46, inten, { mono: true, size: 9.5, color: 'var(--ink)' }));
    body.push(cap(470, y + 26, ridge, { mono: true, size: 9.5 }));
    body.push(cap(470, y + 46, verdict, { size: 9.5, color: verdict === '宽裕' ? 'var(--ink-soft)' : 'var(--seal-deep)', weight: '650' }));
    body.push(cap(668, y + 36, g === 'l2' ? '✓' : '!', { size: 14, anchor: 'end', color: g === 'l2' ? 'var(--ink-faint)' : 'var(--seal)' }));
  });
  body.push(pathPulse('M 360 116 V 130', { dur: 1.2, delay: 0.3 }));
  body.push(pathPulse('M 360 194 V 208', { dur: 1.2, delay: 0.8 }));

  // 需求 vs 供给放大
  body.push(gradCard(UID, 'panel', 36, 286, 648, 60, '#c6c0af'));
  body.push(cap(52, 308, 'shared 侧每 k 步要供给 HBM 侧 16 倍流量（8192 对 512 B）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 328, '但 shared 带宽上限只是 HBM 每 SM 份额的 10 倍（253 对 25.4 GB/s）——需求放大超过供给放大', { size: 9.5 }));
  body.push(cap(52, 344, '强度对 ridge 之比：shared 4/29.6 ≈ 0.14 比 HBM 64/295 ≈ 0.22 更紧', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 358, 648, 44, [
    '「搬进 shared 就完事」不成立：补缺口靠 broadcast（降服务流量）、swizzle（消冲突乘数）、wgmma（B 直喂改供给结构）',
    'broadcast 后每 warp 每 k 步 distinct 流量 288 B（对请求 1024 B 省 3.56 倍），有效强度 14.2 仍低于 shared ridge 29.6',
  ]));

  return scene(720, 414, body, { label: '三级层级 ridge 对比：HBM→shared 强度 64 对 ridge 295 紧，shared→register 强度 4 到 14.2 对 ridge 29.6 紧，register→MMA 宽裕；shared 需求放大 16 倍超过供给放大 10 倍，瓶颈逐级上移' }).svg();
}

/* ============================================================
 * 4.3 §5（afterHeading）— tile 三预算 + 方阵最优 + 256 悬崖
 * ============================================================ */
function tileBudgets() {
  const UID = 'g4n';
  const body = [];
  body.push(gradDefs(UID, [['shd', '#f5efe2', '#ece0c8'], ['reg', '#f7edde', '#f0e1c8'], ['occ', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'tile 越大强度越高，但三个预算各砍一刀——目标：预算内取最大 tile（式 2 单调升）', { size: 12, color: 'var(--ink-soft)' }));

  const budgets = [
    ['shd', 36, 'shared 容量（式 5）', 'S_sh = n_stage·(T_M+T_N)·T_K·bytes', '单缓冲 16 KB / 双缓冲 32 KB', '上限 227 KB（静态 48 KB）', '#cbb98d'],
    ['reg', 250, 'register 容量', '累加器 r_M·r_N = 64 个（主项）', '每线程 R_th ≤ 255', 'block 总量 ≤ 65536', '#c6c0af'],
    ['occ', 464, 'occupancy', '四约束取 min（3.4 式 1）', '双缓冲 T_K=32：shared 6 / reg 2', '= 2 blocks，register 绑定', '#aebcd2'],
  ];
  budgets.forEach(([g, x, title, f, l1, l2, stroke]) => {
    body.push(gradCard(UID, g, x, 48, 200, 116, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="72" font-size="12.5">${title}</text>`);
    body.push(cap(x + 16, 94, f, { size: 8, mono: true }));
    body.push(cap(x + 16, 116, l1, { size: 8.8 }));
    body.push(cap(x + 16, 136, l2, { size: 8.8, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 154, g === 'occ' ? 'O = 0.25' : '', { mono: true, size: 8.8, color: 'var(--seal-deep)' }));
  });

  // 方阵最优
  body.push(gradCard(UID, 'panel', 36, 180, 316, 92, '#c6c0af'));
  body.push(cap(52, 202, '固定周长，方阵最优（命题 3）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 224, '128×256（周长 384）→ I = 85.33', { mono: true, size: 9 }));
  body.push(cap(52, 244, '192×192（同周长）→ I = 96', { mono: true, size: 9, color: 'var(--ink)' }));
  body.push(cap(52, 262, '偏斜白白多付容量，CUTLASS 默认方阵', { size: 8.5, color: 'var(--ink-faint)' }));

  // 256 悬崖
  body.push(gradCard(UID, 'bad', 368, 180, 316, 92, '#cf9d92'));
  body.push(cap(384, 202, 'T_tile = 256 两条路都死', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 224, '保 256 线程 → r=16，累加器 256 > 255', { size: 8.8 }));
  body.push(cap(384, 244, '保 r=8 → 1024 线程，regs 131072 > 65536', { size: 8.8 }));
  body.push(cap(384, 262, '大 tile 要靠 warp-group MMA 摊累加器（5.2）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 286, 648, 44, [
    'T_K 在式 (2) 里约去、不改强度，却线性吃 shared 预算——T_K 的选择是延迟与预算问题，不是强度问题',
    '三个预算不独立：T_M·T_N = threads_block·r_M·r_N，加大 tile 要么加 register tile（平方涨）要么加线程（线性涨），都挤 register',
  ]));

  return scene(720, 342, body, { label: 'tile 三预算：shared 容量式 5 单缓冲 16 KB 双缓冲 32 KB 上限 227 KB，register 累加器 64 个每线程上限 255 总量 65536，occupancy 四约束取 min 得 2 blocks register 绑定；固定周长方阵最优 192 给 96 高于 128×256 的 85.33，T_tile 256 两条路都撞上限' }).svg();
}

/* ============================================================
 * 4.3 §6（block 1）— double buffering 时序
 * ============================================================ */
function doubleBuffer() {
  const UID = 'g4f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['comp', '#f8ebe6', '#f1d8cf'], ['load', '#f5efe2', '#ece0c8'], ['lat', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, '双缓冲：计算 tile k 的同时预取 k+1——τ_db = max(t_comp, t_lat+t_load)，藏的是等待、不是流量', { size: 12, color: 'var(--ink-soft)' }));

  const tc = node({ id: 'tc', x: 36, y: 52, w: 180, h: 44, role: 'attn', title: 't_comp = 139.9 ns', sub: '2·T_M·T_N·T_K / F_SM', mono: true, titleSize: 11.5, subSize: 8 });
  const tl = node({ id: 'tl', x: 250, y: 52, w: 180, h: 44, role: 'cache', title: 't_load = 645.2 ns', sub: '16 KB ÷ 25.4 GB/s 份额', mono: true, titleSize: 11.5, subSize: 8 });
  const tt = node({ id: 'tt', x: 464, y: 52, w: 180, h: 44, role: 'proj', title: 't_lat = 261.6 ns', sub: '478.8 cycles @1.83 GHz [B]', mono: true, titleSize: 11.5, subSize: 8 });
  nodes.push(tc, tl, tt); body.push(tc.svg, tl.svg, tt.svg);
  body.push(cap(52, 118, '装载完成 ≈ t_lat + t_load = 906.8 ns（首字节延迟 + 传输服务，上界；单份 16 KB 在飞已超 6.6 KB 带宽延迟积）', { mono: true, size: 9 }));

  // 同步版时序（0.42 px/ns）
  body.push(cap(140, 152, '同步版', { size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="150" y="136" width="380.9" height="20" rx="3"/>`);
  body.push(cap(340, 150, '装载 tile k（t_lat + t_load）', { size: 8.5, anchor: 'middle', color: 'var(--ink)' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="530.9" y="136" width="58.8" height="20" rx="3"/>`);
  body.push(cap(560, 150, '计算 k', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(`<rect x="589.7" y="136" width="60" height="20" rx="3" fill="none" stroke="rgb(24 27 32 / 0.22)" stroke-dasharray="4 4"/>`);
  body.push(cap(620, 150, '装载 k+1…', { size: 7.5, anchor: 'middle' }));
  body.push(cap(150, 174, 'τ_sync = 1046.7 ns/tile——计算只占 13.4%，等待全暴露', { size: 9 }));

  // 双缓冲时序
  body.push(cap(140, 212, '计算', { size: 9, anchor: 'end' }));
  body.push(cap(140, 244, '装载', { size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="150" y="196" width="58.8" height="20" rx="3"/>`);
  body.push(cap(179, 210, 'tile k', { size: 7.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(`<rect x="208.8" y="196" width="322.1" height="20" rx="3" fill="none" stroke="rgb(24 27 32 / 0.22)" stroke-dasharray="4 4"/>`);
  body.push(cap(220, 210, '等装载完成（766.9 ns）', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="530.9" y="196" width="58.8" height="20" rx="3"/>`);
  body.push(cap(560, 224, 'tile k+1', { size: 7, anchor: 'middle' }));
  body.push(cap(600, 210, '⋯', { size: 11 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="150" y="228" width="380.9" height="20" rx="3"/>`);
  body.push(cap(160, 242, '装载 tile k+1（算 k 之初发射）', { size: 8.5, color: 'var(--ink)' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="530.9" y="228" width="119" height="20" rx="3"/>`);
  body.push(cap(590, 242, 'tile k+2…', { size: 8, anchor: 'middle', color: 'var(--ink)' }));
  body.push(pathPulse('M 152 238 H 648', { dur: 2.2, delay: 0.4 }));
  body.push(pathPulse('M 152 206 H 588', { dur: 2.2, delay: 0 }));
  body.push(sunkBand(150, 258, 534, 24, ['稳态 τ_db = max(139.9, 906.8) = 906.8 ns（装载主导）——加速 1046.7/906.8 = 1.154，上界 2'], { size: 9 }));

  body.push(cap(52, 306, '完全隐藏 iff t_comp ≥ t_lat+t_load，必要条件 I_blk ≥ R——本例 I=64 ≪ 295，双缓冲只藏掉计算那一段；T_K=64：1831.8/1552.0 = 1.180', { size: 9.5 }));
  body.push(cap(52, 324, '容量代价：S_sh 16→32 KB，shared 项 13→6 blocks；register 项 2 更紧、b_act 不变——register 绑定下 occupancy 无损（容量仍实付）', { size: 9.5 }));
  body.push(sealCallout(36, 334, 648, 26, [
    '坑：双缓冲不是带宽优化——max 里 t_load 地板纹丝不动；load-bound 提强度（大 tile/L2）或加 stage（4.4：3-stage 645.2 ns，1.62×）',
  ], { size: 9 }));

  return scene(720, 372, body, { label: '双缓冲时序：同步版每 tile 装载 906.8 ns 加计算 139.9 ns 串行共 1046.7 ns；双缓冲计算 tile k 与装载 tile k+1 重叠，稳态每 tile 取两者最大值 906.8 ns，加速 1.154' }).svg();
}

/* ============================================================
 * 4.4 §2（afterHeading）— cp.async：免 register + group 语义
 * ============================================================ */
function cpAsyncGroups() {
  const UID = 'g4o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['sync', '#f8ebe6', '#f1d8cf'], ['async', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'cp.async：global→shared 直达、免中间 register——发射后立即返回，搬运在后台走', { size: 12, color: 'var(--ink-soft)' }));

  // 同步路径
  body.push(gradCard(UID, 'sync', 36, 48, 648, 64, '#cf9d92'));
  body.push(cap(52, 70, '同步版：register 是必经中转', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  const sg = node({ id: 'sg', x: 52, y: 78, w: 90, h: 26, role: 'data', title: 'global', titleSize: 9.5 });
  const sr = node({ id: 'sr', x: 200, y: 78, w: 90, h: 26, role: 'attn', title: 'register', titleSize: 9.5 });
  const ss = node({ id: 'ss', x: 348, y: 78, w: 90, h: 26, role: 'cache', title: 'shared', titleSize: 9.5 });
  nodes.push(sg, sr, ss); body.push(sg.svg, sr.svg, ss.svg);
  body.push(edge(sg, sr, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 's1' }));
  body.push(arrowHead(sr.left[0], sr.left[1], 1, 0));
  body.push(edge(sr, ss, { nodes, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 's2' }));
  body.push(arrowHead(ss.left[0], ss.left[1], 1, 0));
  body.push(cap(470, 95, 'load + store 两条指令，warp 发射后 stall 等', { size: 9, color: 'var(--ink-faint)' }));

  // 异步路径
  body.push(gradCard(UID, 'async', 36, 124, 648, 64, '#a9bfa9'));
  body.push(cap(52, 146, '异步版：cp.async 直达，免中间 register', { size: 9.5, weight: '650' }));
  const ag = node({ id: 'ag', x: 52, y: 154, w: 90, h: 26, role: 'data', title: 'global', titleSize: 9.5 });
  const as = node({ id: 'as', x: 348, y: 154, w: 90, h: 26, role: 'cache', title: 'shared', titleSize: 9.5 });
  nodes.push(ag, as); body.push(ag.svg, as.svg);
  body.push(edge(ag, as, { nodes, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'a1' }));
  body.push(arrowHead(as.left[0], as.left[1], 1, 0));
  body.push(cap(245, 160, 'cp.async（16 B）', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(470, 171, 'non-blocking：发射即返回，降 register 压力', { size: 9, color: 'var(--ink-faint)' }));

  // group 语义
  body.push(gradCard(UID, 'panel', 36, 200, 648, 86, '#c6c0af'));
  body.push(cap(52, 222, 'group 完成语义（PTX 逐字）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 244, 'commit_group：把未提交的拷贝打包成组', { size: 9 }));
  body.push(cap(52, 262, 'wait_group N：等到至多 N 个最新组未完成，其余全完成', { size: 9 }));
  body.push(cap(52, 280, '组间无序，依赖必须显式同步；wait_all = commit + wait_group 0', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(400, 244, '双缓冲关键：wait_prior(1)', { mono: true, size: 9, color: 'var(--ink)' }));
  body.push(cap(400, 262, '留最新 1 组（预取）在飞、等当前 tile', { size: 8.8 }));
  body.push(cap(400, 280, '末 tile 无预取须切 wait_prior(0)', { size: 8.8, color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 298, 648, 44, [
    '坑：__syncthreads() 不保证 cp.async 完成——barrier 只同步线程到达，读到旧数据是未定义行为且可能静默',
    '规避：先 wait_group/wait_prior（保本线程拷贝完成）再 __syncthreads()（保跨线程可见），两步缺一不可',
  ]));

  return scene(720, 354, body, { label: 'cp.async 对比同步路径：同步版 global→register→shared 两条指令 warp stall 等，异步版 cp.async global→shared 直达免中间 register 发射即返回；commit_group 打包 wait_group N 留最新 N 组，双缓冲 wait_prior(1) 末 tile 切 0' }).svg();
}

/* ============================================================
 * 4.4 §4（block 0）— 3-stage 流水时序
 * ============================================================ */
function multiStagePipeline() {
  const UID = 'g4g';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['mech', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 24, '3-stage 流水（S=3：2 份预取 + 1 份计算）：算 tile k 之初发射 tile k+2——2 份装载在飞，完成被 (S−1)τ_S 盖住', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 52, '序章：装 tile 0、tile 1（填满预取份）；首 tile 装载无计算可藏，填充段占 K/T_K = 128 步的约 1/128，可略', { size: 9.5 }));

  // 时序（130 px/tile 稳态槽；t_comp 28.2 px、t_lat+t_load 182.7 px）
  // 装载拆上下两子行：相邻两份错开展示，行内不重叠、描边显边界，跨行竖直重叠区 = 2 份在飞
  body.push(cap(140, 86, '计算', { size: 9, anchor: 'end' }));
  body.push(cap(140, 146, '装载', { size: 9, anchor: 'end' }));
  for (let i = 0; i < 4; i++) {
    const x = 150 + i * 130;
    body.push(cap(x + 14, 68, `tile ${i}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<rect class="dia-bar dia-bar-seal" x="${x}" y="72" width="28.2" height="20" rx="3"/>`);
    if (i < 3) body.push(`<rect x="${x + 28.2}" y="72" width="101.8" height="20" rx="3" fill="none" stroke="rgb(24 27 32 / 0.16)" stroke-dasharray="4 4"/>`);
  }
  body.push(cap(229, 86, '等下一份装好的缓冲', { size: 7.5, anchor: 'middle' }));
  body.push(cap(150, 108, '计算 139.9 ns/tile；稳态槽余量等缓冲——τ 由 t_load 地板封顶', { size: 8.5 }));
  body.push(cap(150, 122, '算 tile k 之初发射 tile k+2（缓冲 (k−1) mod S 刚释放）；相邻两份装载错开到上下两行显示', { size: 8.5 }));
  const loads = [[150, 182.7, 'tile 2', 124], [410, 182.7, 'tile 4', 124], [280, 182.7, 'tile 3', 144], [540, 109.9, 'tile 5…', 144]];
  loads.forEach(([x, w, lab, y]) => {
    body.push(`<rect class="dia-bar dia-bar-warm" x="${x}" y="${y}" width="${w}" height="16" rx="3" stroke="rgb(24 27 32 / 0.30)" stroke-width="1"/>`);
    body.push(cap(x + 6, y + 11.5, lab, { mono: true, size: 8, color: 'var(--ink)' }));
  });
  body.push(pathPulse('M 152 132 H 590', { dur: 2.4, delay: 0.3 }));
  body.push(pathPulse('M 282 152 H 648', { dur: 2.4, delay: 0.9 }));
  body.push(cap(52, 184, '恒有 2 份装载重叠：2 × 645.2 = 1290.4 ≥ 906.8——不等待条件 (S−1)·τ_S ≥ t_lat + t_load 满足', { size: 9.5, weight: '650' }));

  body.push(sunkBand(36, 196, 648, 40, [
    'τ_S = max(t_comp, t_load, (t_lat+t_load)/(S−1))（式 1）：S=2 → 906.8；S=3 → max(139.9, 645.2, 453.4) = 645.2 ns',
    'S_min = 1 + ⌈906.8/645.2⌉ = 3（式 2）——带宽地板由强度决定（4.3 式 2），流水只能逼近、不能突破；再加 stage 无收益',
  ], { size: 9 }));

  // 加速对比条（0.28 px/ns）
  [['同步版', 1046.7, 'soft', '每 tile 基准'], ['双缓冲 S=2', 906.8, 'warm', '1.154×'], ['3-stage S=3', 645.2, 'seal', '1.622× 对同步']].forEach(([lab, v, tone, note], i) => {
    const y = 248 + i * 26;
    body.push(cap(240, y + 12, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="250" y="${y}" width="${(v * 0.28).toFixed(1)}" height="16" rx="3"/>`);
    body.push(cap(250 + v * 0.28 + 8, y + 12, `${v} ns · ${note}`, { mono: true, size: 9 }));
  });

  body.push(cap(52, 346, '延迟主导推论：预取 stage 数 × t_comp ≥ t_lat——T_K=32 需 S≥3（261.6/139.9 = 1.87）；T_K=64 需 S≥2（279.8 ≥ 261.6 盖住首字节延迟）', { size: 9.5 }));
  body.push(cap(52, 364, 'stage 容量：S_sh = S·m_tile = 48 KB（T_K=32，shared 项 4 blocks）/ 96 KB（T_K=64）；register 项 2 更紧 → O=0.25 不变，可加到 shared 触顶', { size: 9 }));
  body.push(sealCallout(36, 374, 648, 26, [
    '两级 overlap 正交：3.3 stream 级把 H2D 藏进 kernel 执行（copy engine）；本节 tile 级把 HBM 装载藏进 tile 计算（cp.async/TMA）',
  ], { size: 9 }));

  return scene(720, 412, body, { label: '3-stage 流水时序：序章装满两份预取，计算 tile 0 到 3 每槽 645.2 ns，装载 tile 2 起错开发射恒有两份在飞；稳态取计算、带宽、摊薄完成时间三项最大值 645.2 ns，对同步加速 1.622' }).svg();
}

/* ============================================================
 * 4.4 §3（afterHeading）— TMA descriptor + mbarrier tx-count
 * ============================================================ */
function tmaMbarrier() {
  const UID = 'g4h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cp', '#f7edde', '#f0e1c8'], ['tma', '#ecf0f6', '#dfe4ee'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'TMA：descriptor 硬件搬运——单线程发 2 条（A/B 各一），mbarrier 按字节计数（cp.async 1024 条）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 300, h: 150, label: 'cp.async（sm_80+）：软件逐线程' }));
  body.push(cap(52, 84, '256 线程 × 4 条 = 1024 条 cp.async', { mono: true, size: 9.5, weight: '650', color: 'var(--ink)' }));
  body.push(cap(52, 100, '每条 16 B（4/8/16 粒度）· 每条附地址算术', { size: 9 }));
  body.push(cap(52, 118, 'global→shared 免中间 register（降 register 压力）', { size: 9 }));
  body.push(cap(52, 136, '完成：commit_group 打包 · wait_group N 留最新 N 组', { size: 9 }));
  body.push(cap(52, 154, '组间无序；16 B 粒度可 .cg bypass L1', { size: 9 }));
  body.push(cap(52, 172, '地址生成开销随 tile 字节线性涨 → TMA 的动机', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 368, y: 48, w: 316, h: 150, label: 'TMA（sm_90+）：descriptor 硬件' }));
  const tm = node({ id: 'tm', x: 384, y: 74, w: 130, h: 44, role: 'cache', title: 'tensor-map 128 B', sub: 'host 侧一次性创建', titleSize: 10.5, subSize: 8 });
  const el = node({ id: 'el', x: 534, y: 74, w: 134, h: 44, role: 'attn', title: 'elected 单线程', sub: '2 条 bulk.tensor · A/B 各一', titleSize: 10.5, subSize: 7.5 });
  nodes.push(tm, el); body.push(tm.svg, el.svg);
  body.push(edge(tm, el, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 't' }));
  body.push(arrowHead(el.left[0], el.left[1], 1, 0));
  body.push(cap(384, 140, '1D–5D 张量 · stride/offset/边界全硬件接管', { size: 9 }));
  body.push(cap(384, 158, '硬件 swizzle 32/64/96/128 B · cluster 内 multicast', { size: 9 }));
  body.push(cap(384, 176, 'cuTensorMapEncodeTiled → __grid_constant__ 参数', { mono: true, size: 8 }));

  // mbarrier 计数链
  const ex = node({ id: 'ex', x: 36, y: 224, w: 150, h: 48, role: 'norm', title: 'expect_tx 16384 B', sub: 'A 8192 + B 8192（每 stage）', mono: true, titleSize: 10.5, subSize: 8 });
  const mv = node({ id: 'mv', x: 222, y: 224, w: 150, h: 48, role: 'op', title: 'TMA 硬件搬运', sub: '完成自动 complete_tx 扣减', titleSize: 11, subSize: 8 });
  const mb = node({ id: 'mb', x: 408, y: 224, w: 150, h: 48, role: 'attn', title: 'mbarrier tx-count', sub: '字节计数归零 + 到达数齐', titleSize: 10.5, subSize: 8 });
  const cs = node({ id: 'cs', x: 594, y: 224, w: 90, h: 48, role: 'proj', title: '消费者', sub: 'try_wait 放行', titleSize: 10.5, subSize: 7.5 });
  nodes.push(ex, mv, mb, cs); body.push(ex.svg, mv.svg, mb.svg, cs.svg);
  [[ex, mv, 0.4], [mv, mb, 0.8], [mb, cs, 1.2]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(52, 296, 'tx-count 本质是字节计数（whitepaper 逐字）——与 4.3 强度计算用的是同一组流量数字；Hopper 等待 sleep 对前代 spin（不烧发射槽）', { size: 9.5 }));

  body.push(sunkBand(36, 306, 648, 24, ['发射：cp.async 1024 条（地址软件）对 TMA 2 条（A/B 各一，地址硬件）——tile 越大差距越大；descriptor 2×128 B 占流量 1.2×10⁻⁷'], { size: 9 }));
  body.push(sealCallout(36, 340, 648, 44, [
    '完成只认 async-group 与 mbarrier（PTX 逐字）：__syncthreads() 不保证 cp.async 完成——先 wait 再 barrier，两步缺一不可',
    '适用：大 tile/多维/边界多用 TMA（GEMM/FA/im2col）；细粒度/散乱/sm_80 兼容用 cp.async；不规则小张量 descriptor 建了不值',
  ]));

  return scene(720, 396, body, { label: 'TMA 与 mbarrier：cp.async 需 1024 条软件逐线程指令，TMA 由 128 B tensor-map 描述符加 elected 单线程两条指令（A/B 各一）硬件搬运；expect_tx 记入 16384 B（A 8192 + B 8192），硬件完成自动扣减，tx-count 归零且到达数齐才放行消费者' }).svg();
}

/* ============================================================
 * 4.4 §5（afterHeading）— CUTLASS pipeline：full/empty barrier 交接
 * ============================================================ */
function pipelineHandshake() {
  const UID = 'g4p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['prod', '#f7edde', '#f0e1c8'], ['cons', '#ecf0f6', '#dfe4ee'], ['full', '#ecf2ec', '#dfe9df'], ['empty', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 24, 'CUTLASS PipelineTmaAsync：producer/consumer 用 full/empty 两组 mbarrier 交接 S 份缓冲', { size: 12, color: 'var(--ink-soft)' }));

  // producer 列
  body.push(gradCard(UID, 'prod', 36, 48, 300, 176, '#cbb98d'));
  body.push(cap(52, 70, 'producer warp（elected 单线程发 TMA）', { size: 9.5, weight: '650' }));
  const psteps = [['producer_acquire', '等 empty：缓冲已被 consumer 释放'], ['producer_expect_transaction', 'expect_tx 记字节（A+B 共 16384）'], ['tma_load ×2', 'A/B 各一条，落 stage 的 A/B 区'], ['producer_commit', 'TMA 场景可 No-Op（硬件已更新）']];
  psteps.forEach(([m, d], i) => {
    const y = 92 + i * 32;
    body.push(cap(52, y, m, { mono: true, size: 8.8, color: 'var(--ink)' }));
    body.push(cap(52, y + 14, d, { size: 8.3, color: 'var(--ink-faint)' }));
  });

  // consumer 列
  body.push(gradCard(UID, 'cons', 384, 48, 300, 176, '#aebcd2'));
  body.push(cap(400, 70, 'consumer warp-group（wgmma 计算）', { size: 9.5, weight: '650' }));
  const csteps = [['consumer_wait', '等 full：tx-count 达期望'], ['wgmma(acc, smem)', '异步 MMA，发射即返回（1.3）'], ['consumer_release', 'empty arrive：缓冲可复用'], ['++state', 'index 循环、phase 翻转']];
  csteps.forEach(([m, d], i) => {
    const y = 92 + i * 32;
    body.push(cap(400, y, m, { mono: true, size: 8.8, color: 'var(--ink)' }));
    body.push(cap(400, y + 14, d, { size: 8.3, color: 'var(--ink-faint)' }));
  });

  // 中间 barrier 环
  const fb = node({ id: 'fb', x: 348, y: 88, w: 24, h: 40, role: 'norm', title: '', titleSize: 8 });
  const eb = node({ id: 'eb', x: 348, y: 150, w: 24, h: 40, role: 'attn', title: '', titleSize: 8 });
  nodes.push(fb, eb); body.push(fb.svg, eb.svg);
  body.push(cap(360, 84, 'full', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(360, 206, 'empty', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge([336, 108], [348, 108], { nodes, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'f1' }));
  body.push(edge([372, 108], [384, 108], { nodes, pulse: true, dur: 1.2, delay: 0.7, uid: UID, eid: 'f2' }));
  body.push(edge([384, 170], [372, 170], { nodes, pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: 'e1' }));
  body.push(edge([348, 170], [336, 170], { nodes, pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'e2' }));

  // 缓冲环
  body.push(gradCard(UID, 'panel', 36, 240, 648, 56, '#c6c0af'));
  body.push(cap(52, 262, 'S 份缓冲环：full_barrier_[Stages] 记「数据就绪」，empty_barrier_[Stages] 记「缓冲释放」', { size: 9.5 }));
  for (let i = 0; i < 3; i++) {
    const x = 52 + i * 90;
    body.push(`<g class="dia-node dia-node-cache"><rect x="${x}" y="270" width="80" height="18" rx="5"/></g>`);
    body.push(cap(x + 40, 283, `stage ${i}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(340, 283, 'index 循环 · phase 翻转 · 两组 barrier 各 Stages 份', { size: 8.8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 308, 648, 44, [
    'TMA 硬件完成时自动 complete_tx，producer_commit 可 No-Op；cp.async 路径则须软件 commit（§2）',
    '坑：旧类名 PipelineTmaUmmaAsync 不在当前 sm90_pipeline.hpp（4.9.0）——引类名以当前版本清单为准，跨版本先对 CHANGELOG',
  ]));

  return scene(720, 364, body, { label: 'CUTLASS pipeline 交接：producer 经 producer_acquire 等 empty、expect_transaction 记 16384 字节、两条 tma_load、commit 可 No-Op；consumer 经 consumer_wait 等 full、wgmma、release 发 empty；full/empty 两组 mbarrier 各 Stages 份管理 S 份缓冲环' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  // 4.1
  { dim: 'gpu', slug: '04-kernel-memory-optimization/01-coalescing-vectorization', replacesBlock: 0, title: 'coalescing 判定：distinct sector 数——跨度公式 63 对 32、4 对 5', svg: coalescingSectors },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/01-coalescing-vectorization', afterHeading: /^## 3\. /, title: 'stride 饱和律：η = 1/min(s, 8)——32-sector 地板 419 GB/s', svg: strideSaturation },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/01-coalescing-vectorization', afterHeading: /^## 4\. /, title: '向量化 float4：省指令与 request（4→1），不省 sector（16→16）', svg: vectorLoad },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/01-coalescing-vectorization', afterHeading: /^## 5\. /, title: 'AoS vs SoA：布局决定 stride——838 对 3352 GB/s 与 misaligned 两层', svg: layoutAlign },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/01-coalescing-vectorization', afterHeading: /^## 6\. /, title: 'strideCopy 时间：40.04 对 320.33 μs——Nsight 两代指标同一计算', svg: copyTime },
  // 4.2
  { dim: 'gpu', slug: '04-kernel-memory-optimization/02-shared-memory-bank-conflicts', replacesBlock: 0, title: 'bank 映射与冲突判定：k = max u_b——stride-32 只剩 7.3 GB/s', svg: bankConflict },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/02-shared-memory-bank-conflicts', afterHeading: /^## 4\. /, title: 'padding vs swizzle：gcd 定律与异或双射——transpose 1056 对 64 周期', svg: paddingSwizzle },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/02-shared-memory-bank-conflicts', afterHeading: /^## 6\. /, title: '放置三路：register / shuffle / shared——冲突是访问模式属性，可消除', svg: placementPaths },
  // 4.3
  { dim: 'gpu', slug: '04-kernel-memory-optimization/03-tiling-data-reuse', replacesBlock: 0, title: 'GEMM tiling 数据流：复用 1 → O(T)，强度 0.5 → 64 FLOP/byte', svg: gemmTiling },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/03-tiling-data-reuse', afterHeading: /^## 4\. /, title: '三级层级：需求放大 16× 超供给 10×——瓶颈从 HBM 移到 shared', svg: levelRidges },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/03-tiling-data-reuse', afterHeading: /^## 5\. /, title: 'tile 三预算：shared/register/occupancy——方阵最优与 256 悬崖', svg: tileBudgets },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/03-tiling-data-reuse', replacesBlock: 1, title: 'double buffering：τ = max(t_comp, t_lat+t_load)——加速 1.154', svg: doubleBuffer },
  // 4.4
  { dim: 'gpu', slug: '04-kernel-memory-optimization/04-async-copy-pipelining', afterHeading: /^## 2\. /, title: 'cp.async：免中间 register 直达——commit/wait group 与 __syncthreads 坑', svg: cpAsyncGroups },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/04-async-copy-pipelining', afterHeading: /^## 3\. /, title: 'TMA descriptor + mbarrier：1024 条对 2 条，tx-count 按字节计数', svg: tmaMbarrier },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/04-async-copy-pipelining', replacesBlock: 0, title: '3-stage 流水：2 份在飞盖住 906.8 ns——带宽地板 645.2 ns（1.622×）', svg: multiStagePipeline },
  { dim: 'gpu', slug: '04-kernel-memory-optimization/04-async-copy-pipelining', afterHeading: /^## 5\. /, title: 'CUTLASS pipeline：full/empty barrier 交接 S 份缓冲——commit 可 No-Op', svg: pipelineHandshake },
];