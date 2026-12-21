// gpu P6（06-low-precision-attention-kernels）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言对齐试点 gpu-p02.mjs（渐变卡+软阴影+缓动脉冲+设计化 callout+人话标签）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。
// census：6.1 block0 位布局 / block1 MX 块；6.2 block0 物化对融合 / block1 Marlin mainloop / block2 lop3 dequant；
//         6.3 block0 FA2 mainloop；6.4 block0 seesaw。新增 9 图补无图主要节（afterHeading 精确命中一行）。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';
import { computeFaTileBudgetState, faTileBudgetStates } from './learning/fa-tile-budget.mjs';
import { computeFa3Phase, fa3PhaseStates } from './learning/fa3-pingpong.mjs';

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
  lines.forEach((t, i) => { s += cap(x + 12, y + 17 + i * 16, t, { size: 10, color: 'var(--seal-deep)' }); });
  return s;
};
const sunkBand = (UID, x, y, w, h, text, mono = true) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { mono, size: 10.5, weight: '650' });

/* ============================================================
 * 6.1 §2（block 0）— 低精度格式位布局（s/e/m 比例 + 范围/ULP）
 * ============================================================ */
function formatBitLayout() {
  const UID = 'g6a';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, '指数位买动态范围、尾数位买相对精度 —— BF16 与 FP16 同 16 bit，分配正好相反', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 36, 40, 648, 250, '#cbb98d'));
  body.push(cap(52, 60, '位布局（s/e/m 按位宽比例）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(452, 60, 'bias', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(540, 60, '最大有限', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(640, 60, 'ULP@1', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  const fmt = [
    ['FP16', 1, 5, 10, 15, '65504', '2^-10'],
    ['BF16', 1, 8, 7, 127, '3.39e38', '2^-7'],
    ['TF32', 1, 8, 10, 127, '3.40e38', '2^-10'],
    ['E4M3', 1, 4, 3, 7, '448', '2^-3'],
    ['E5M2', 1, 5, 2, 15, '57344', '2^-2'],
    ['E2M1', 1, 2, 1, 1, '6', '2^-1'],
  ];
  fmt.forEach(([name, s, e, m, bias, mx, ulp], i) => {
    const y = 78 + i * 34;
    const total = s + e + m;
    const W = 290, x0 = 118;
    const ws = W * s / total, we = W * e / total, wm = W * m / total;
    body.push(cap(52, y + 4, name, { mono: true, size: 10.5 }));
    body.push(`<rect x="${x0}" y="${y - 11}" width="${ws}" height="19" rx="2" fill="#181b20"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${x0 + ws}" y="${y - 11}" width="${we}" height="19" rx="2" fill="#ecf0f6" stroke="#aebcd2" stroke-width="1"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15 + 0.08).toFixed(2)}" x="${x0 + ws + we}" y="${y - 11}" width="${wm}" height="19" rx="2" fill="#f5efe2" stroke="#cbb98d" stroke-width="1"/>`);
    if (we > 26) body.push(cap(x0 + ws + we / 2, y + 2, `e${e}`, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
    if (wm > 26) body.push(cap(x0 + ws + we + wm / 2, y + 2, `m${m}`, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
    body.push(cap(452, y + 4, String(bias), { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(540, y + 4, mx, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(640, y + 4, ulp, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  body.push(cap(118, 282, '黑=符号 · 蓝=指数 · 米=尾数', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 312, 'BF16 拿 3 个尾数位换指数位：范围 ≈40 → ≈261 binade（与 FP32 同量级），ULP 2^-10 → 2^-7 —— bf16 训练免 loss scaling 的格式根据', { size: 9.5 }));
  body.push(sealCallout(36, 322, 648, 26, ['E4M3 走 canonical-NaN 最大 448：误用 NONE 闭式得 480（把 NaN 码位当有限数），误用 IEEE 式得 240（少一个 binade）']));
  body.push(cap(36, 366, 'E2M1 无特殊值、16 码全有限，正数集 {0,0.5,1,1.5,2,3,4,6}，最大相对舍入误差 25%（E4M3 6.25% 的 4 倍）—— FP4 靠细粒度 scale 压误差（§4）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 380, body, { label: '低精度格式位布局：FP16 BF16 TF32 E4M3 E5M2 E2M1 的符号指数尾数按位宽比例条，配 bias 最大有限数与 ULP，BF16 与 FP16 分配相反' }).svg();
}

/* ============================================================
 * 6.1 §3（afterHeading）— FP32 累加：误差界对比（新增）
 * ============================================================ */
function fp32Accum() {
  const UID = 'g6m';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'K=4096 个乘积累加，累加器精度不够误差就累积放大 —— FP32 累加把误差压到输入量化误差之下', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '累加误差最坏界 (K−1)·u（命题 2，K=4096）—— 条宽示意、未按比例，数值以标注为准', { size: 10 }));

  // 三条累加误差界（相对误差；条宽为手挑示意、非比例——误差界跨 5 个数量级，图内已加尺度注，数值以标注为准）
  const rows = [
    ['FP16 累加', '≈2.0（>100%）', 250, 'bad', true, '最坏情形结果可完全失真'],
    ['BF16 累加', '≈16', 300, 'bad', true, '更不可用'],
    ['FP32 累加', '≈2.44e-4（0.024%）', 60, 'ok', false, '被输入量化误差盖过'],
  ];
  rows.forEach(([name, val, w, g, hot, note], i) => {
    const y = 66 + i * 52;
    body.push(cap(150, y + 12, name, { size: 10, anchor: 'end', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${w}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(160 + w + 8, y + 12, val, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(160, y + 30, note, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(sunkBand(UID, 36, 224, 648, 26, 'FP32 累加误差 ≈ BF16 输入误差(3.9e-3)的 1/16 · E4M3 输入误差(6.25e-2)的 1/256 → 累加不再是精度瓶颈'));
  body.push(cap(36, 268, '边界：K 很小（如 K=16 短归约）时 FP16 界 ≈0.007（0.7%），容忍度高的 epilogue 可用；GEMM 主循环 K=4096 量级必须 FP32', { size: 9.5 }));
  body.push(sealCallout(36, 280, 648, 26, ['硬件还有一层：TC 内部累加链有效精度低于名义 FP32（V3 约 14 bit），每 128 元素提升到 CUDA Core FP32 主累加器（两级累加，6.2）']));

  return scene(720, 320, body, { label: 'FP32 累加误差界对比：K4096 时 FP16 约 2.0 BF16 约 16 不可用，FP32 约 2.44e-4 为 BF16 输入误差十六分之一 E4M3 二百五十六分之一，累加不是瓶颈' }).svg();
}

/* ============================================================
 * 6.1 §4（block 1）— MX/NVFP4 块 scale 布局 + 粒度权衡
 * ============================================================ */
function mxBlockScale() {
  const UID = 'g6b';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '块缩放：每若干元素共享一个 scale，把局部动态范围收进格式窗口 —— 粒度换精度', { size: 12.5, color: 'var(--ink-soft)' }));

  // MXFP4 块
  body.push(gradCard(UID, 'panel', 36, 44, 648, 44, '#cbb98d'));
  body.push(cap(52, 70, 'MXFP4', { mono: true, size: 11 }));
  body.push(`<rect x="120" y="56" width="20" height="22" rx="3" fill="#f5efe2" stroke="#cbb98d" stroke-width="1.2"/>`);
  body.push(cap(130, 52, '1B', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<rect x="143" y="56" width="300" height="22" rx="3" fill="#ecf0f6" stroke="#aebcd2" stroke-width="1.2"/>`);
  body.push(cap(293, 71, 'E2M1 ×32 = 16B', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(112, 71, 'E8M0', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(460, 71, '17B/32 = 0.53125 B/元素 · 压缩 3.76×', { size: 9.5 }));

  // NVFP4 块
  body.push(gradCard(UID, 'panel', 36, 96, 648, 52, '#cbb98d'));
  body.push(cap(52, 122, 'NVFP4', { mono: true, size: 11 }));
  body.push(`<rect x="120" y="108" width="20" height="22" rx="3" fill="#f5efe2" stroke="#cbb98d" stroke-width="1.2"/>`);
  body.push(cap(130, 104, '1B', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<rect x="143" y="108" width="150" height="22" rx="3" fill="#ecf0f6" stroke="#aebcd2" stroke-width="1.2"/>`);
  body.push(cap(218, 123, 'E2M1 ×16 = 8B', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(112, 123, 'UE4M3', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(310, 123, '9B/16 = 0.5625 B/元素 · 3.56×', { size: 9.5 }));
  body.push(cap(310, 140, '+ tensor 级 FP32 global scale 4B（长 tensor 摊薄可略）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 粒度-精度权衡：利用率生长条
  body.push(cap(36, 172, 'scale 台阶与动态范围利用率（组 absmax a=6.1，E2M1 元素最大 V=6）：', { size: 10 }));
  body.push(cap(150, 195, 'E8M0 台阶 100%', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="184" width="${50.8 * 3}" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(160 + 50.8 * 3 + 6, 195, '50.8%', { mono: true, size: 9 }));
  body.push(cap(150, 219, 'UE4M3 台阶 12.5%', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="208" width="${90.4 * 3}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 90.4 * 3 + 6, 219, '90.4%', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 246, 'E8M0 纯指数（bias 127）乘 scale = 指数加减、无尾数舍入；UE4M3 = 7-bit 无符号（8-bit 容器 MSB 补零），不是 E4M3', { size: 9.5 }));
  body.push(sealCallout(36, 256, 648, 26, ['NVFP4 用 +5.9% 字节（0.5625/0.53125）买 8 倍细 scale 台阶 + 2 倍细块 —— 压缩比略低（3.56 对 3.76）却精度更稳']));
  body.push(cap(36, 300, '每元素字节：MXFP8 1.03125（1.94×）· MXFP4 0.53125（3.76×）· NVFP4 0.5625（3.56×）· INT4-g128 0.515625（3.88×）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 314, body, { label: 'MX 与 NVFP4 块 scale 布局：MXFP4 一字节 E8M0 加 32 个 E2M1，NVFP4 一字节 UE4M3 加 16 个 E2M1，粒度权衡利用率 50.8 对 90.4' }).svg();
}

/* ============================================================
 * 6.1 §5（afterHeading）— 吞吐比 = 指令 k 几何比（datasheet 核对）
 * ============================================================ */
function throughputKRatio() {
  const UID = 'g6c';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '两个 2 倍从哪来：吞吐比 = 指令 k 几何比 —— 位宽减半，乘加电路每周期塞进 2 倍元素', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 42, 648, 116, '#cbb98d'));
  body.push(cap(52, 62, 'H100：同 m64n128 几何，发射间隔不变', { size: 10, color: 'var(--ink-faint)' }));
  body.push(cap(210, 92, 'BF16 m64n128k16', { mono: true, size: 10, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="220" y="80" width="${16 * 8}" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(220 + 64, 74, 'k16', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(210, 128, 'FP8 m64n128k32', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="220" y="116" width="${32 * 8}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(220 + 128, 110, 'k32', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(560, 92, 't_issue 64 cyc', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(560, 128, 't_issue 64 cyc', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(648, 110, '2×', { size: 16, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 178, 'B200：BF16 k16 基准，packed 路径才跑满 4 倍', { size: 10 }));
  const rows = [
    ['BF16 k16', 16, '#c9c4b8', '1×'],
    ['unpacked k32', 32, '#cbb98d', '2×'],
    ['packed MXF4 k64', 64, 'url(#g6c-seal)', '4×'],
  ];
  rows.forEach(([name, k, fill, ratio], i) => {
    const y = 190 + i * 24;
    body.push(cap(210, y + 12, name, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.15).toFixed(2)}" x="220" y="${y}" width="${k * 6}" height="15" rx="3" fill="${fill}"/>`);
    body.push(cap(220 + k * 6 + 8, y + 12, ratio, { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  });

  body.push(sunkBand(UID, 36, 268, 648, 26, 'datasheet 核对（命题 3）：H100 1978.9/989.4 = 2.0001 ↔ k32/k16；B200 9000/2250 = 4 ↔ UMMA_K 64/16'));
  body.push(sealCallout(36, 302, 648, 26, ['FP4 喂进 MXF8F6F4 unpacked 路径只 2 倍（UMMA_K 32）；4 倍须走 packed MXF4/NVFP4 专用 MMA（UMMA_K 64、K-major）']));

  return scene(720, 342, body, { label: '吞吐比等于指令 k 几何比：H100 BF16 k16 对 FP8 k32 同发射间隔得 2 倍，B200 packed MXF4 k64 得 4 倍，unpacked k32 只 2 倍' }).svg();
}

/* ============================================================
 * 6.1 §6（afterHeading）— scale 三条硬件消费路径（新增）
 * ============================================================ */
function scalePaths() {
  const UID = 'g6n';
  const body = [];
  body.push(gradDefs(UID, [['p1', '#eef1f4', '#e2e7ec'], ['p2', '#f7edde', '#f0e1c8'], ['p3', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'scale 算出来由谁乘回去：三条硬件消费路径，对应三种 kernel 结构', { size: 12.5, color: 'var(--ink-soft)' }));

  const paths = [
    ['p1', 50, '#aebcd2', '① epilogue 全局 scale', 'per-tensor / per-channel', 'GEMM 收尾一次性乘', 'W8A8 INT8（SmoothQuant）', '最便宜，但粒度粗、outlier 容忍低'],
    ['p2', 122, '#cbb98d', '② 软件 mainloop 分段提升', 'fine-grained（K 方向每 128）', '段末乘 scale 提升到 FP32 主累加器', 'DeepGEMM SM90 FP8', 'scale 折进累加结构，分段累加'],
    ['p3', 194, '#cf9d92', '③ 硬件 block-scaling MMA', 'per-32 / per-16 块', 'Tensor Core 指令原生消费 SFA/SFB', 'Blackwell tcgen05 MX/NVFP4', '软件免手工乘 scale'],
  ];
  paths.forEach(([g, y, stroke, name, gran, pos, rep, note], i) => {
    body.push(gradCard(UID, g, 36, y, 648, 60, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 22}" font-size="12.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 40}" font-size="9">${gran}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 22}" text-anchor="end" font-size="10" fill="var(--ink-soft)">${pos}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 40}" text-anchor="end" font-size="9">${rep} · ${note}</text>`);
    if (i < 2) {
      body.push(`<path class="dia-edge" d="M 360 ${y + 60} V ${y + 72}"/>`);
      body.push(pathPulse(`M 360 ${y + 60} V ${y + 72}`, { dur: 1.2, delay: 0.3 + i * 0.5 }));
      body.push(arrowHead(360, y + 72, 0, 1));
    }
  });

  body.push(sealCallout(36, 268, 648, 40, ['NVFP4/MXFP4 的块 scale 走路径③，这是 Blackwell FP4 吞吐翻倍的指令基础；', 'INT4 在 Hopper 无原生 MMA，dequant 必须软件做进 mainloop（路径②的变体，6.2 Marlin lop3）']));

  return scene(720, 322, body, { label: 'scale 三条消费路径：epilogue 全局 per-tensor 收尾乘，软件 mainloop 每 128 分段提升 FP32，硬件 block-scaling MMA 原生消费 SFA SFB；NVFP4 走路径三' }).svg();
}

/* ============================================================
 * 6.2 §2（block 0）— 物化三遍 对 融合一遍（dequant 必须融合）
 * ============================================================ */
function materializeVsFused() {
  const UID = 'g6d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'dequant 必须融合：物化 FP16 中间矩阵多出一整遍 HBM 写+读，比 bf16 基线还慢 2.26 倍', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '物化（materialize）：HBM 三遍', { size: 10.5, color: 'var(--seal-deep)' }));
  const m1 = node({ id: 'm1', x: 36, y: 64, w: 100, h: 40, role: 'data', title: 'INT4 权重', sub: '0.515625 B/权重', titleSize: 10, subSize: 7.5 });
  const m2 = node({ id: 'm2', x: 206, y: 64, w: 110, h: 40, role: 'op', title: 'dequant kernel', sub: '读 INT4 写 FP16', titleSize: 10, subSize: 7.5 });
  const m3 = node({ id: 'm3', x: 386, y: 64, w: 130, h: 40, role: 'cache', title: 'FP16 中间矩阵', sub: '落 HBM（写2B+读2B）', titleSize: 10, subSize: 7.5 });
  const m4 = node({ id: 'm4', x: 586, y: 64, w: 98, h: 40, role: 'plain', title: 'cuBLAS GEMM', sub: '读 FP16 2B', titleSize: 10, subSize: 7.5 });
  nodes.push(m1, m2, m3, m4); body.push(m1.svg, m2.svg, m3.svg, m4.svg);
  [[m1, m2, '读0.515625'], [m2, m3, '写2B'], [m3, m4, '读2B']].forEach(([a, b, lab], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.3, delay: i * 0.3, uid: UID, eid: `m${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    body.push(cap((a.right[0] + b.left[0]) / 2, 78, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });

  body.push(cap(36, 132, '融合（fused）：HBM 一遍，FP16 中间值在寄存器里生灭', { size: 10.5, color: 'var(--ink-soft)' }));
  const f1 = node({ id: 'f1', x: 36, y: 144, w: 100, h: 40, role: 'data', title: 'INT4 权重', sub: '0.515625 B/权重', titleSize: 10, subSize: 7.5 });
  const f2 = node({ id: 'f2', x: 206, y: 144, w: 280, h: 40, role: 'attn', title: 'GEMM mainloop 寄存器内 dequant', sub: 'lop3 + magic-number（§4）', titleSize: 10.5, subSize: 8 });
  const f3 = node({ id: 'f3', x: 556, y: 144, w: 128, h: 40, role: 'proj', title: 'Tensor Core', sub: 'mma.m16n8k16', titleSize: 10.5, subSize: 8 });
  nodes.push(f1, f2, f3); body.push(f1.svg, f2.svg, f3.svg);
  body.push(edge(f1, f2, { nodes, pulse: true, dur: 1.3, delay: 0.2, uid: UID, eid: 'f0', arrow: false }));
  body.push(arrowHead(f2.left[0], f2.left[1], 1, 0));
  body.push(cap(171, 158, '读0.515625', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(edge(f2, f3, { nodes, pulse: true, dur: 1.3, delay: 0.7, uid: UID, eid: 'f1', arrow: false }));
  body.push(arrowHead(f3.left[0], f3.left[1], 1, 0));

  body.push(cap(36, 210, '统一算例层 [4096,4096]（16.78M 权重）HBM 流量 / 带宽下界时间：', { size: 10 }));
  const bars3 = [
    ['物化 75.8 MB / 22.6 μs', 75.8, 'bad'],
    ['bf16 33.55 MB / 10.0 μs', 33.55, 'warm'],
    ['融合 8.65 MB / 2.58 μs', 8.65, 'ok'],
  ];
  bars3.forEach(([lab, v, g], i) => {
    const y = 220 + i * 24;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="36" y="${y}" width="${v * 6}" height="14" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(36 + v * 6 + 8, y + 11, lab, { mono: true, size: 9 }));
  });

  body.push(sunkBand(UID, 36, 296, 648, 26, '物化/融合 = 4.515625/0.515625 = 8.76；融合对 bf16 加速 10.0/2.58 = 3.88（理想 2/0.515625）'));
  body.push(sealCallout(36, 330, 648, 26, ['物化比 bf16 还慢 2.26× —— 量化本为省带宽，物化反而涨带宽；临界 batch≈76，实测近理想只到 16–32（dequant 指令竞争发射槽）']));

  return scene(720, 370, body, { label: '物化对融合：物化读 INT4 写 FP16 再读 FP16 三遍 HBM，融合只读 INT4 一遍寄存器内 dequant，流量 75.8 对 8.65 MB，物化比 bf16 慢 2.26 倍' }).svg();
}

/* ============================================================
 * 6.2 §3（block 1）— Marlin mainloop 数据流（cache policy 分化）
 * ============================================================ */
function marlinMainloop() {
  const UID = 'g6e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'Marlin mainloop：权重 B 读完即逐出、激活 A/C 常驻 L2，dequant 在寄存器里完成', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, 'STAGES=4 · T_M=16/T_N=128/T_K=128（batch≤16）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(96, 70, 'HBM', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(266, 70, 'shared（4 stage）', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(456, 70, '寄存器', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(630, 70, 'Tensor Core', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  const a1 = node({ id: 'a1', x: 36, y: 82, w: 120, h: 40, role: 'data', title: 'A FP16', sub: '激活', titleSize: 10.5, subSize: 8 });
  const b1 = node({ id: 'b1', x: 36, y: 142, w: 120, h: 40, role: 'data', title: 'B INT4', sub: '权重', titleSize: 10.5, subSize: 8 });
  const s1 = node({ id: 's1', x: 36, y: 202, w: 120, h: 40, role: 'data', title: 'scale', sub: 'per-group', titleSize: 10.5, subSize: 8 });
  const a2 = node({ id: 'a2', x: 196, y: 82, w: 140, h: 40, role: 'cache', title: 'sh_a', sub: 'cp.async.cg', mono: true, titleSize: 10.5, subSize: 8 });
  const b2 = node({ id: 'b2', x: 196, y: 142, w: 140, h: 40, role: 'cache', title: 'sh_b', sub: '读完即逐出', mono: true, titleSize: 10.5, subSize: 8 });
  const s2 = node({ id: 's2', x: 196, y: 202, w: 140, h: 40, role: 'cache', title: 'sh_s', sub: 'cp.async 新组时', mono: true, titleSize: 10.5, subSize: 8 });
  const reg = node({ id: 'reg', x: 376, y: 112, w: 160, h: 120, role: 'proj', title: '', titleSize: 10.5 });
  const tc = node({ id: 'tc', x: 576, y: 142, w: 108, h: 60, role: 'attn', title: 'Tensor Core', sub: 'm16n8k16', titleSize: 10.5, subSize: 8 });
  nodes.push(a1, b1, s1, a2, b2, s2, reg, tc);
  body.push(a1.svg, b1.svg, s1.svg, a2.svg, b2.svg, s2.svg, reg.svg, tc.svg);
  body.push(cap(456, 132, '寄存器内还原', { size: 10.5, anchor: 'middle', weight: '650', color: 'var(--ink)' }));
  body.push(cap(456, 152, 'frag_a（ldmatrix 搬入）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(456, 170, 'frag_b_quant → lop3 还原', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(456, 188, '→ FragB · frag_s → hmul2', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(456, 210, '（FP16 中间值不落 HBM）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  [[a1, a2], [b1, b2], [s1, s2]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.3, delay: i * 0.3, uid: UID, eid: `h${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(edge(a2, reg, { nodes, portFrom: a2.right, portTo: reg.top, pulse: true, dur: 1.3, delay: 0.4, uid: UID, eid: 'ra', arrow: false }));
  body.push(edge(b2, reg, { nodes, portFrom: b2.right, portTo: reg.left, pulse: true, dur: 1.3, delay: 0.7, uid: UID, eid: 'rb', arrow: false }));
  body.push(edge(s2, reg, { nodes, portFrom: s2.right, portTo: reg.bottom, pulse: true, dur: 1.3, delay: 1.0, uid: UID, eid: 'rs', arrow: false }));
  body.push(edge(reg, tc, { nodes, pulse: true, dur: 1.3, delay: 1.4, uid: UID, eid: 'rt', arrow: false }));
  body.push(arrowHead(tc.left[0], tc.left[1], 1, 0));
  body.push(cap(556, 164, 'mma', { mono: true, size: 8, anchor: 'middle' }));

  body.push(sealCallout(36, 252, 648, 40, ['权重 B 只读一次、不污染 L2（L2 留给 A/C）—— A/C 常驻 L2 是命题 2「A-L2 设定」成立的工程手段；', 'A 常驻 L2 强度 62.06 对 A 走 HBM 41.8（比 bf16 3.88 对 2.94）；split-K partial 经 shared 归约']));

  return scene(720, 306, body, { label: 'Marlin mainloop 数据流：A FP16 B INT4 scale 经 cp.async 进 shared 四 stage，寄存器内 ldmatrix 与 lop3 dequant 与 hmul2，喂 Tensor Core，B 读完即逐出 A C 常驻 L2' }).svg();
}

/* ============================================================
 * 6.2 §4（block 2）— lop3 + magic-number 指令级 dequant
 * ============================================================ */
function lop3Dequant() {
  const UID = 'g6f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'magic-number dequant：FP16 在 [1024,2048) 区间 ULP=1，nibble OR 进 0x6400 尾数精确 —— 无需 I2F 转换', { size: 12, color: 'var(--ink-soft)' }));

  // q nibble strip
  body.push(cap(36, 68, 'q (int32)', { mono: true, size: 10 }));
  for (let i = 0; i < 8; i++) {
    const x = 120 + i * 60;
    body.push(`<rect x="${x}" y="54" width="56" height="22" rx="3" fill="#f3f1ea" stroke="#c6c0af" stroke-width="1"/>`);
    body.push(cap(x + 28, 69, `n${7 - i}`, { mono: true, size: 9.5, anchor: 'middle' }));
  }
  body.push(cap(120, 92, 'LO 取 n0,n4 · HI 取 n1,n5 · q>>8 取 n2,n3,n6,n7（抽取序对齐 reshuffle）', { mono: true, size: 8.5 }));

  // LO 路径
  const l1 = node({ id: 'l1', x: 36, y: 104, w: 180, h: 36, role: 'op', title: 'lop3<0xea>(q,LO,EX)', sub: '(q&LO)|EX', mono: true, titleSize: 9.5, subSize: 7.5 });
  const l2 = node({ id: 'l2', x: 256, y: 104, w: 140, h: 36, role: 'data', title: 'fp16(1024+n)', mono: true, titleSize: 10 });
  const l3 = node({ id: 'l3', x: 436, y: 104, w: 120, h: 36, role: 'op', title: '−1032', sub: 'hsub2', mono: true, titleSize: 10, subSize: 7.5 });
  const l4 = node({ id: 'l4', x: 596, y: 104, w: 88, h: 36, role: 'attn', title: 'n−8', mono: true, titleSize: 11 });
  nodes.push(l1, l2, l3, l4); body.push(l1.svg, l2.svg, l3.svg, l4.svg);
  [[l1, l2], [l2, l3], [l3, l4]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `l${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(36, 156, 'LO 路径', { size: 9, color: 'var(--ink-faint)' }));

  // HI 路径
  const h1 = node({ id: 'h1', x: 36, y: 164, w: 180, h: 36, role: 'op', title: 'lop3<0xea>(q,HI,EX)', sub: '(q&HI)|EX', mono: true, titleSize: 9.5, subSize: 7.5 });
  const h2 = node({ id: 'h2', x: 256, y: 164, w: 140, h: 36, role: 'data', title: 'fp16(1024+16n)', mono: true, titleSize: 10 });
  const h3 = node({ id: 'h3', x: 436, y: 164, w: 120, h: 36, role: 'op', title: '×1/16−72', sub: 'hfma2', mono: true, titleSize: 10, subSize: 7.5 });
  const h4 = node({ id: 'h4', x: 596, y: 164, w: 88, h: 36, role: 'attn', title: 'n−8', mono: true, titleSize: 11 });
  nodes.push(h1, h2, h3, h4); body.push(h1.svg, h2.svg, h3.svg, h4.svg);
  [[h1, h2], [h2, h3], [h3, h4]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: 0.4 + i * 0.3, uid: UID, eid: `h${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(36, 216, 'HI 路径', { size: 9, color: 'var(--ink-faint)' }));

  // 常数核算
  const consts = ['EX=0x6400=1024', 'SUB=0x6408=1032', 'MUL=0x2c00=1/16', 'ADD=0xd480=−72'];
  consts.forEach((t, i) => {
    const n = node({ id: `k${i}`, x: 36 + i * 164, y: 230, w: 150, h: 34, role: 'plain', title: t, mono: true, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(cap(36, 288, 'lop3 LUT 0xea=(a&b)|c 一条完成「掩码取 nibble + OR magic」；第二 nibble 用 >>8（非 bfe）；zero-point −8 融进 SUB/ADD', { size: 9.5 }));
  body.push(sunkBand(UID, 36, 298, 648, 26, '每 8 权重 13 条 CUDA-core + 2 mma = 1.625+0.25/权重；全落 INT/FP16 管线，无 I2F'));
  body.push(sealCallout(36, 332, 648, 26, ['B=16 每权重 16 MAC 落 25–50 预算内 → dequant 藏进 mma 执行阴影；B>25–50 预算耗尽加速塌']));

  return scene(720, 372, body, { label: 'lop3 magic-number dequant：q 八 nibble 经 LO 与 HI 两路掩码 OR 0x6400 得 fp16 1024+n 与 1024+16n，减 1032 或乘 1/16 减 72 均得 n−8，无需 I2F' }).svg();
}

/* ============================================================
 * 6.2 §5（afterHeading）— dequant↔MMA 双管线重叠 + MAC 预算（新增）
 * ============================================================ */
function dualPipeline() {
  const UID = 'g6o';
  const body = [];
  body.push(gradDefs(UID, [['tc', '#f8ebe6', '#f1d8cf'], ['cuda', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'dequant 与 MMA 走不同管线：排好顺序就互相重叠，排不好就互相等', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, 'm 内循环让 mma(j) 之后紧跟 dequant(j+1)，两条管线交错饱和（mma.sync 无关指令可继续发射）', { size: 9.5, color: 'var(--ink-faint)' }));

  // 两条泳道交错
  body.push(cap(140, 84, 'Tensor Core', { size: 9.5, anchor: 'end' }));
  body.push(cap(140, 122, 'CUDA Core', { size: 9.5, anchor: 'end' }));
  for (let c = 0; c < 4; c++) {
    const x = 150 + c * 128;
    body.push(gradCard(UID, 'tc', x, 68, 120, 26, '#cf9d92', 6));
    body.push(cap(x + 60, 85, `mma(j=${c})`, { mono: true, size: 9, anchor: 'middle' }));
    if (c < 3) {
      body.push(gradCard(UID, 'cuda', x + 64, 106, 120, 26, '#aebcd2', 6));
      body.push(cap(x + 124, 123, `dequant(j=${c + 1})`, { mono: true, size: 9, anchor: 'middle' }));
    }
  }
  body.push(cap(360, 152, '同一时刻：Tensor Core 算 mma(j)，CUDA Core 同时做下一批 dequant —— 重叠藏住指令开销', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  // MAC 预算
  body.push(cap(36, 180, '每权重「配得起」25–50 次 Tensor Core MAC（FLOP:byte ≈ 100–200）；每权重恰好参与 B 次 MAC：', { size: 10 }));
  body.push(cap(150, 205, 'B=16', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="194" width="${16 * 6}" height="14" rx="3" fill="url(#${UID}-ok)"/>`);
  body.push(cap(160 + 16 * 6 + 8, 205, '16 MAC 落预算内 → 藏住', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(150, 229, 'B>50', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="218" width="${50 * 6}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 50 * 6 + 8, 229, '预算耗尽 → 加速塌', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sunkBand(UID, 36, 250, 648, 26, '指令开销：每 8 权重 13 CUDA-core + 2 mma（1.625+0.25/权重）；理论上界 batch≈76 是纯带宽值，未计 dequant 成本'));
  body.push(cap(36, 296, '这就是 README 近理想 4× 只到 batch 16–32 的指令级根据；64–128 仍显著加速，集成 vLLM 端到端至多 2.8×', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 310, body, { label: 'dequant 与 MMA 双管线重叠：Tensor Core 算 mma j 时 CUDA Core 做下一批 dequant；B16 每权重 16 MAC 落 25 到 50 预算内藏住开销，B 大于 50 预算耗尽加速塌' }).svg();
}

/* ============================================================
 * 6.2 §6（afterHeading）— DeepGEMM 两级累加 + SM90/SM100（新增）
 * ============================================================ */
function deepgemmScaling() {
  const UID = 'g6p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seg', '#eef1f4', '#e2e7ec'], ['acc', '#f7edde', '#f0e1c8'], ['sm90', '#ecf0f6', '#dfe6ef'], ['sm100', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'fine-grained scale 每 128 元素一变，折不进事后全局 scale —— 必须分段累加、段末提升', { size: 12.5, color: 'var(--ink-soft)' }));

  // 分段累加流
  body.push(cap(36, 52, '两级累加（K 方向每 128 一段）：', { size: 10 }));
  const seg = node({ id: 'seg', x: 36, y: 64, w: 180, h: 44, role: 'proj', title: 'Tensor Core 段内累加', sub: '无 scale，每 128 K 深 4 条 wgmma', titleSize: 10, subSize: 7.5 });
  const pro = node({ id: 'pro', x: 270, y: 64, w: 180, h: 44, role: 'op', title: '段末乘 scale_a×scale_b', sub: '提升到 FP32 主累加器', titleSize: 10, subSize: 7.5 });
  const acc = node({ id: 'acc', x: 504, y: 64, w: 180, h: 44, role: 'attn', title: 'CUDA Core FP32 累加', sub: 'TC 累加器清零重起', titleSize: 10, subSize: 7.5 });
  nodes.push(seg, pro, acc); body.push(seg.svg, pro.svg, acc.svg);
  body.push(edge(seg, pro, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'sp', arrow: false }));
  body.push(arrowHead(pro.left[0], pro.left[1], 1, 0));
  body.push(edge(pro, acc, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'pa', arrow: false }));
  body.push(arrowHead(acc.left[0], acc.left[1], 1, 0));
  const loop = 'M 594 108 V 126 H 126 V 108';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(pathPulse(loop, { dur: 2.2, delay: 0.9 }));
  body.push(arrowHead(126, 108, 0, -1));
  body.push(cap(360, 140, '下一段（谓词按 fragment 选 scale，scale 读先于 warpgroup_arrive）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // SM90 vs SM100
  body.push(gradCard(UID, 'sm90', 36, 158, 316, 76, '#aebcd2'));
  body.push(cap(52, 180, 'SM90（Hopper）', { size: 11, weight: '650' }));
  body.push(cap(336, 180, '路径② 软件乘', { size: 9.5, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(52, 200, 'FP32 scale（4 字节），软件 promotion', { size: 9 }));
  body.push(cap(52, 218, 'gran_k 仅 128', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'sm100', 368, 158, 316, 76, '#cf9d92'));
  body.push(cap(384, 180, 'SM100（Blackwell）', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 180, '路径③ 硬件消费', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 200, 'packed UE8M0（1 字节，为 FP32 的 1/4）', { size: 9 }));
  body.push(cap(384, 218, 'tcgen05 原生消费 · MXF4 UMMA_K 64 / 其余 32', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 248, 648, 26, ['SF 值须为精确 2 的幂（device 断言）—— 纯指数约束的硬件兑现；DeepJIT 运行时按 shape 特化、磁盘缓存摊掉编译成本']));

  return scene(720, 288, body, { label: 'DeepGEMM 两级累加：Tensor Core 段内无 scale 累加，段末乘 scale a scale b 提升 CUDA Core FP32 主累加器再清零；SM90 FP32 软件乘对 SM100 packed UE8M0 硬件消费' }).svg();
}

/* ============================================================
 * 6.2 §7（afterHeading）— grouped GEMM variable-M 调度（新增）
 * ============================================================ */
function groupedGemm() {
  const UID = 'g6q';
  const body = [];
  body.push(gradDefs(UID, [['cont', '#ecf0f6', '#dfe6ef'], ['mask', '#f7edde', '#f0e1c8'], ['inv', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'MoE 每个 expert 收到的 token 数不同：调度器把 blockIdx 映到 (expert, m_block) 并跳过无效块', { size: 12.5, color: 'var(--ink-soft)' }));

  // contiguous
  body.push(gradCard(UID, 'cont', 36, 48, 316, 116, '#aebcd2'));
  body.push(cap(52, 70, 'contiguous（训练 fwd / prefill）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 90, 'CPU 知 M_j：token 按 expert 排序拼接', { size: 9 }));
  body.push(cap(52, 108, '+ offsets，每段对齐 M block（默认 128）', { size: 9 }));
  body.push(cap(52, 128, 'blockIdx 经 cumsum 映到 (group, m_block)', { mono: true, size: 8.5 }));
  body.push(cap(52, 148, '负值标记 padding 行 → 跳过', { size: 8.5, color: 'var(--ink-faint)' }));

  // masked
  body.push(gradCard(UID, 'mask', 368, 48, 316, 116, '#cbb98d'));
  body.push(cap(384, 70, 'masked（decode + CUDA Graph）', { size: 10.5, weight: '650' }));
  body.push(cap(384, 90, 'CPU 不知 M_j：预分配静态容量 buffer', { size: 9 }));
  body.push(cap(384, 108, '+ GPU 侧每 expert 计数', { size: 9 }));
  body.push(cap(384, 128, '计数决定哪些 M block 有效', { mono: true, size: 8.5 }));
  body.push(cap(384, 148, '无效块只等 barrier、不算', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 172, 'blockIdx 经 cumsum 扫描依次落到各 expert 的 m_block（负值 = padding 跳过）：', { size: 9, color: 'var(--ink-faint)' }));
  const exp = [['#aebcd2'], ['#aebcd2'], ['#cbb98d'], ['#cbb98d'], ['#a9bfa9'], ['#cf9d92']];
  exp.forEach(([c], i) => {
    body.push(`<rect class="sig-cell" style="--i:${(i * 0.2).toFixed(2)}" x="${36 + i * 44}" y="178" width="36" height="16" rx="3" fill="${c}"/>`);
    body.push(cap(36 + i * 44 + 18, 190, `b${i}`, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(320, 190, '→ expert A/A/B/B/C/pad', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(360, 214, '「形状静态、内容动态」：buffer 形状不变可被 CUDA Graph 捕获，kernel 读 GPU 计数跳无效块', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 226, 648, 40, ['masked layout 不消除块粒度浪费：有效行不足一个 tile 仍按整块算（μ=32 给 75% 浪费）；', '它消除的是 CPU 同步与动态 shape —— padding 浪费计算归 inference 3.3 命题 2']));

  return scene(720, 280, body, { label: 'grouped GEMM variable-M：contiguous CPU 知 M j 用 offsets cumsum 映 blockIdx，masked CPU 不知用 GPU 计数跳无效块；形状静态内容动态可被 CUDA Graph 捕获，不消除块粒度浪费' }).svg();
}

/* ============================================================
 * 6.3 §3（afterHeading）— tile 预算参数图（W-F1 学习图，原位升级）
 * 共享 compute 在 learning/fa-tile-budget.mjs：SVG 与全部文字数值同源，
 * 构建期把 4 档预设 × desktop/mobile 全部预渲染，客户端只切换序列化状态。
 * 形式跟随教学任务：先画 Q/K/V tile 与累加器的物理位置，再给两条资源 meter；
 * 超限档用斜纹填充 + 「超限 N/不可行」文字双重编码，不单靠颜色。
 * 无 SMIL、无 sig-* 签名动画（学习图不做签名动画）；R_aux=28 留在可见图内。
 * ============================================================ */
function faTileBudget(options = {}) {
  const layout = options.layout ?? 'desktop';
  const stateId = options.state ?? 'tm128-tn64';
  const d = computeFaTileBudgetState(stateId);
  const mobile = layout === 'mobile';
  const body = [];

  // 估宽换行（CJK/全角=1em，ASCII=0.62em，空格/nbsp 0.32em；破折号/圈码按全角保守计）。
  // 断行机会只在空格与 CJK 字间：ASCII token（含 glue 后的「80 KiB」「35%」）整体不拆。
  const CJK = /[⺀-鿿-﫿＀-￯—①-⑳]/;
  const wrap = (text, size, budget) => {
    const glued = text.replace(/(\d)\s+(KiB|regs\/thread|regs|B|%)/g, '$1 $2');
    const widthOf = (s) => [...s].reduce((w, ch) => w + (CJK.test(ch) ? size : ch === ' ' || ch === ' ' ? size * 0.32 : size * 0.62), 0);
    const units = [];
    glued.split(' ').forEach((token, ti) => {
      const sep = ti === 0 ? '' : ' ';
      if (!CJK.test(token)) { units.push({ text: token, sep }); return; }
      let run = '';
      let first = true;
      for (const ch of token) {
        if (CJK.test(ch)) {
          if (run) { units.push({ text: run, sep: first ? sep : '' }); run = ''; first = false; }
          units.push({ text: ch, sep: first ? sep : '' });
          first = false;
        } else run += ch;
      }
      if (run) units.push({ text: run, sep: first ? sep : '' });
    });
    const lines = [];
    let line = '';
    for (const u of units) {
      const candidate = line ? line + u.sep + u.text : u.text;
      if (line && widthOf(candidate) > budget) { lines.push(line); line = u.text; }
      else line = candidate;
    }
    if (line) lines.push(line);
    return lines;
  };
  const verdictColor = d.valid ? 'var(--ink)' : 'var(--seal-deep)';
  // 超限段的斜纹（secondary encoding）：id 由 emitter 按 state/layout 命名空间化。
  const hatchDefs = '<defs><pattern id="g6h-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
    '<line x1="0" y1="0" x2="0" y2="6" stroke="var(--fig-seal)" stroke-width="2.5"/></pattern></defs>';
  body.push(hatchDefs);

  // register meter：刻度 0–400，255 上限刻线 + 刻线正下方的「255」直标；超出部分斜纹。
  // 轴端「刻度 0–400」另置，不与 255 直标混位。
  const regMeter = (x, y, w, size) => {
    const scale = w / 400;
    const limitX = x + 255 * scale;
    body.push(`<rect x="${x}" y="${y}" width="${w}" height="${mobile ? 14 : 16}" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.2"/>`);
    body.push(`<rect x="${x}" y="${y}" width="${(Math.min(d.totalRegs, 255) * scale).toFixed(1)}" height="${mobile ? 14 : 16}" rx="4" fill="var(--fig-seal-bright)"/>`);
    if (d.totalRegs > 255) {
      body.push(`<rect x="${limitX.toFixed(1)}" y="${y}" width="${((d.totalRegs - 255) * scale).toFixed(1)}" height="${mobile ? 14 : 16}" fill="url(#g6h-hatch)" stroke="var(--fig-seal)" stroke-width="1" stroke-dasharray="3 2"/>`);
    }
    body.push(`<line x1="${limitX.toFixed(1)}" y1="${y - 4}" x2="${limitX.toFixed(1)}" y2="${y + (mobile ? 16 : 18)}" stroke="var(--seal)" stroke-width="1.5"/>`);
    body.push(cap(limitX, y + (mobile ? 30 : 34), '255', { mono: true, size, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  };

  if (!mobile) {
    /* ---- desktop 720×512 ----
     * 字号下限 14px：641–697px 视口下 prose 轨把 720 viewBox 压到 ~0.816×，
     * 14×0.816≈11.4px 仍守住 ≥11px 有效字号（figure-scoped，不动共享学习图 CSS）。 */
    body.push(cap(36, 26, '增大 tile 先撞哪条上限？先看物理对象，再看两条预算', { size: 14, color: 'var(--ink-soft)' }));
    body.push(cap(684, 26, `T_M=${d.tm} · T_N=${d.tn}`, { mono: true, size: 14, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));

    // ① shared 物理对象：Q/K/V 三份 tile（宽度严格按行数比例，K/V 各一份）。
    body.push(`<rect x="36" y="42" width="648" height="126" rx="14" fill="var(--fig-cache-fill)" stroke="var(--fig-cache-stroke)" stroke-width="1.1"/>`);
    body.push(cap(52, 64, '① shared memory：三份 tile 各占各的（行×d_head，bf16）', { size: 14, color: 'var(--ink-soft)', weight: '650' }));
    const ts = 1.05;
    const tiles = [
      ['Q tile', d.tm, 'var(--fig-proj-fill-strong)', 'var(--fig-proj-stroke)'],
      ['K tile', d.tn, 'var(--fig-cache-fill-strong)', 'var(--fig-cache-stroke)'],
      ['V tile', d.tn, 'var(--fig-cache-fill-strong)', 'var(--fig-cache-stroke)'],
    ];
    let tx = 52;
    for (const [name, rows, fill, stroke] of tiles) {
      const tw = rows * ts;
      body.push(`<rect x="${tx.toFixed(1)}" y="80" width="${tw.toFixed(1)}" height="52" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`);
      body.push(cap(tx + tw / 2, 102, name, { size: 14, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
      body.push(cap(tx + tw / 2, 120, `${rows}×128`, { mono: true, size: 14, anchor: 'middle', color: 'var(--ink-soft)' }));
      tx += tw + 16;
    }
    body.push(cap(52, 152, 'K/V 各一份（式 4 系数 2）；sVt 同址视图不复制 V；O 复用 Q 缓冲不加项', { size: 14, color: 'var(--ink-faint)' }));

    // ② register 物理对象：acc_o+acc_s（fp32）/ P（bf16）/ R_aux 驻寄存器。
    // 块宽按 regs 比例示意，但窄档设最小宽保标签可读——非严格比例，不作比例声称。
    body.push(`<rect x="36" y="180" width="648" height="128" rx="14" fill="var(--fig-attn-fill)" stroke="var(--fig-attn-stroke)" stroke-width="1.1"/>`);
    body.push(cap(52, 202, '② registers：acc_o/acc_s 为 fp32，P 为 bf16（每线程）', { size: 14, color: 'var(--ink-soft)', weight: '650' }));
    const blocks = [
      ['acc_o + acc_s', `${d.accumRegs} regs`, Math.max(d.accumRegs * 1.3, 125), 'var(--fig-attn-fill-strong)', 'var(--fig-attn-stroke-strong)', 'O+S 累加器 fp32'],
      ['P', `${d.pRegs} regs`, Math.max(d.pRegs * 1.3, 70), 'var(--fig-proj-fill-strong)', 'var(--fig-proj-stroke)', 'P（bf16）'],
      ['aux', `${d.auxRegs} regs`, 70, 'var(--fig-data-fill-strong)', 'var(--fig-data-stroke)', 'R_aux=28（教学假设）'],
    ];
    let bx = 52;
    for (const [title, num, bw, fill, stroke, label] of blocks) {
      body.push(`<rect x="${bx.toFixed(1)}" y="214" width="${bw.toFixed(1)}" height="52" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`);
      body.push(cap(bx + bw / 2, 234, title, { size: 14, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
      body.push(cap(bx + bw / 2, 252, num, { mono: true, size: 14, anchor: 'middle', color: 'var(--ink-soft)' }));
      body.push(cap(bx, 284, label, { size: 14, color: 'var(--ink-faint)' }));
      bx += bw + 12;
    }
    body.push(cap(52, 302, 'acc_o：T_M×d_head · acc_s：T_M×T_N；P 每 2 元素 1 reg', { size: 14, color: 'var(--ink-faint)' }));

    // ③④ 两条资源 meter（在物理对象之后）。
    body.push(`<rect x="36" y="324" width="316" height="112" rx="10" fill="var(--fig-norm-fill)" stroke="var(--fig-norm-stroke)" stroke-width="1.1"/>`);
    body.push(cap(52, 346, '③ shared 预算（式 4）', { size: 14, color: 'var(--ink-soft)', weight: '650' }));
    body.push(`<rect x="52" y="358" width="284" height="16" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.2"/>`);
    body.push(`<rect x="52" y="358" width="${(d.sharedBytes / 232448 * 284).toFixed(1)}" height="16" rx="4" fill="var(--fig-norm-stroke-strong)"/>`);
    body.push(cap(52, 394, d.sharedLabel, { size: 14, color: 'var(--ink)' }));
    body.push(cap(52, 414, '(T_M+2T_N)·d_head·bytes', { mono: true, size: 14, color: 'var(--ink-faint)' }));

    body.push(`<rect x="368" y="324" width="316" height="112" rx="10" fill="var(--fig-attn-fill)" stroke="var(--fig-attn-stroke)" stroke-width="1.1"/>`);
    body.push(cap(384, 346, '④ register 预算（式 6）', { size: 14, color: 'var(--seal-deep)', weight: '650' }));
    regMeter(384, 358, 284, 14);
    body.push(cap(668, 392, '刻度 0–400', { mono: true, size: 14, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(cap(384, 408, d.regLabel, { size: 14, color: d.valid ? 'var(--ink)' : 'var(--seal-deep)' }));
    body.push(cap(384, 426, 'T_M(d+1.5T_N)/n_th + R_aux ≤ 255', { mono: true, size: 14, color: 'var(--ink-faint)' }));

    // 结论带（binding + 可行性，全部来自共享 compute）。
    body.push(`<rect x="36" y="448" width="648" height="52" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
    wrap(d.verdict, 14, 624).forEach((line, i) => {
      body.push(cap(48, 470 + i * 18, line, { size: 14, color: verdictColor, weight: '650' }));
    });

    return scene(720, 512, body, {
      label: `tile 预算参数图（T_M=${d.tm}，T_N=${d.tn}，d_head=128，bf16，n_th=128）：shared 里 Q/K/V 三份 tile 共 ${d.sharedKiB} KiB，占 227 KiB 的 ${d.sharedPct}%；每线程寄存器 acc_o+acc_s ${d.accumRegs} + P ${d.pRegs} + R_aux=28 = ${d.totalRegs}/255（${d.remainder}）。${d.verdict}`,
    }).svg();
  }

  /* ---- mobile 320×552 ---- */
  body.push(cap(8, 20, 'tile 预算：先看物理，再看上限', { size: 11, color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(312, 20, `${d.tm}×${d.tn}`, { mono: true, size: 11, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));

  // ① shared 物理对象
  body.push(`<rect x="8" y="32" width="304" height="128" rx="12" fill="var(--fig-cache-fill)" stroke="var(--fig-cache-stroke)" stroke-width="1.1"/>`);
  body.push(cap(16, 50, '① shared：Q/K/V 三份 tile', { size: 11, color: 'var(--ink-soft)', weight: '650' }));
  const ms = 0.55;
  const mtiles = [['Q', d.tm, 'var(--fig-proj-fill-strong)', 'var(--fig-proj-stroke)'], ['K', d.tn, 'var(--fig-cache-fill-strong)', 'var(--fig-cache-stroke)'], ['V', d.tn, 'var(--fig-cache-fill-strong)', 'var(--fig-cache-stroke)']];
  let mx = 16;
  for (const [name, rows, fill, stroke] of mtiles) {
    const tw = rows * ms;
    body.push(`<rect x="${mx.toFixed(1)}" y="60" width="${tw.toFixed(1)}" height="40" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`);
    body.push(cap(mx + tw / 2, 84, name, { size: 11, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
    mx += tw + 8;
  }
  body.push(cap(16, 114, `Q tile ${d.tm}×128 · K tile ${d.tn}×128`, { mono: true, size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(16, 128, `V tile ${d.tn}×128（K/V 各一份，系数 2）`, { size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(16, 146, 'sVt 同址视图；O 复用 Q 缓冲不加项', { size: 11, color: 'var(--ink-faint)' }));

  // ② register 物理对象（块宽按 regs 比例示意，窄档设最小宽保标签可读——非严格比例）。
  body.push(`<rect x="8" y="168" width="304" height="124" rx="12" fill="var(--fig-attn-fill)" stroke="var(--fig-attn-stroke)" stroke-width="1.1"/>`);
  body.push(cap(16, 186, '② registers：O/S fp32 · P bf16', { size: 11, color: 'var(--ink-soft)', weight: '650' }));
  const mblocks = [
    ['O+S', String(d.accumRegs), Math.max(d.accumRegs * 0.62, 86), 'var(--fig-attn-fill-strong)', 'var(--fig-attn-stroke-strong)', 'O+S fp32'],
    ['P', String(d.pRegs), Math.max(d.pRegs * 0.62, 44), 'var(--fig-proj-fill-strong)', 'var(--fig-proj-stroke)', 'P bf16'],
    ['aux', String(d.auxRegs), 44, 'var(--fig-data-fill-strong)', 'var(--fig-data-stroke)', 'R_aux=28'],
  ];
  let mbx = 16;
  for (const [title, num, bw, fill, stroke, label] of mblocks) {
    body.push(`<rect x="${mbx.toFixed(1)}" y="196" width="${bw.toFixed(1)}" height="40" rx="5" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`);
    body.push(cap(mbx + bw / 2, 212, title, { size: 11, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
    body.push(cap(mbx + bw / 2, 228, num, { mono: true, size: 11, anchor: 'middle', color: 'var(--ink-soft)' }));
    body.push(cap(mbx, 252, label, { mono: true, size: 11, color: 'var(--ink-faint)' }));
    mbx += bw + 8;
  }
  body.push(cap(16, 270, 'acc_o：T_M×d_head · acc_s：T_M×T_N', { mono: true, size: 11, color: 'var(--ink-faint)' }));
  body.push(cap(16, 284, 'P 每 2 元素 1 reg；R_aux=28 教学假设', { size: 11, color: 'var(--ink-faint)' }));

  // ③④ 两条资源 meter（纵向堆叠）
  body.push(`<rect x="8" y="300" width="304" height="74" rx="10" fill="var(--fig-norm-fill)" stroke="var(--fig-norm-stroke)" stroke-width="1.1"/>`);
  body.push(cap(16, 318, '③ shared 预算（式 4）', { size: 11, color: 'var(--ink-soft)', weight: '650' }));
  body.push(`<rect x="16" y="326" width="288" height="14" rx="4" fill="none" stroke="var(--rule)" stroke-width="1.2"/>`);
  body.push(`<rect x="16" y="326" width="${(d.sharedBytes / 232448 * 288).toFixed(1)}" height="14" rx="4" fill="var(--fig-norm-stroke-strong)"/>`);
  body.push(cap(16, 358, d.sharedLabel, { size: 11, color: 'var(--ink)' }));

  body.push(`<rect x="8" y="382" width="304" height="90" rx="10" fill="var(--fig-attn-fill)" stroke="var(--fig-attn-stroke)" stroke-width="1.1"/>`);
  body.push(cap(16, 400, '④ register 预算（式 6）', { size: 11, color: 'var(--seal-deep)', weight: '650' }));
  regMeter(16, 408, 288, 11);
  body.push(cap(16, 452, d.regLabel, { size: 11, color: d.valid ? 'var(--ink)' : 'var(--seal-deep)' }));
  body.push(cap(304, 438, '刻度 0–400', { mono: true, size: 11, anchor: 'end', color: 'var(--ink-faint)' }));

  // 结论带
  body.push(`<rect x="8" y="480" width="304" height="64" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  wrap(d.verdict, 11, 288).forEach((line, i) => {
    body.push(cap(16, 498 + i * 14, line, { size: 11, color: verdictColor, weight: '650' }));
  });

  return scene(320, 552, body, {
    label: `tile 预算参数图（T_M=${d.tm}，T_N=${d.tn}，d_head=128，bf16，n_th=128）：shared 里 Q/K/V 三份 tile 共 ${d.sharedKiB} KiB，占 227 KiB 的 ${d.sharedPct}%；每线程寄存器 acc_o+acc_s ${d.accumRegs} + P ${d.pRegs} + R_aux=28 = ${d.totalRegs}/255（${d.remainder}）。${d.verdict}`,
  }).svg();
}

/* ============================================================
 * 6.3 §4（block 0）— FA2 mainloop tile 流水（Q outer / KV inner + rescale）
 * ============================================================ */
function fa2Mainloop() {
  const UID = 'g6g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'FA2 mainloop：Q 外循环（seq 维并行）+ KV 内循环逆序 —— 两条 GEMM 夹 online softmax，O 驻寄存器到 epilogue', { size: 12, color: 'var(--ink-soft)' }));

  const q = node({ id: 'q', x: 36, y: 70, w: 140, h: 50, role: 'cache', title: 'Q tile（shared）', sub: 'Q outer · 驻留单份', titleSize: 10.5, subSize: 8 });
  const kv = node({ id: 'kv', x: 36, y: 150, w: 140, h: 50, role: 'cache', title: 'K/V tile（shared）', sub: 'KV inner 逆序 · cp.async', titleSize: 10.5, subSize: 8 });
  const sg = node({ id: 'sg', x: 210, y: 70, w: 140, h: 50, role: 'attn', title: '③ S = Q·Kᵀ', sub: 'TC mma.sync m16n8k16', titleSize: 10.5, subSize: 8 });
  const as = node({ id: 'as', x: 210, y: 150, w: 140, h: 50, role: 'proj', title: 'acc_s（fp32 reg）', sub: '+ mask（仅 masking 迭代）', titleSize: 10.5, subSize: 8 });
  const sm = node({ id: 'sm', x: 390, y: 150, w: 150, h: 60, role: 'norm', title: '④ softmax_rescale_o', sub: 'exp2 换基准 · m/ℓ 更新', titleSize: 10.5, subSize: 8 });
  const p = node({ id: 'p', x: 390, y: 230, w: 150, h: 40, role: 'data', title: 'P = bf16(acc_s)', sub: 'C→A layout 重排（reg）', titleSize: 10.5, subSize: 8 });
  const pv = node({ id: 'pv', x: 580, y: 230, w: 104, h: 40, role: 'attn', title: '⑤ O += P·V', sub: 'gemm_rs', titleSize: 10.5, subSize: 8 });
  const ao = node({ id: 'ao', x: 580, y: 150, w: 104, h: 50, role: 'proj', title: 'acc_o（reg）', sub: 'fp32 驻留', titleSize: 10.5, subSize: 8 });
  const ep = node({ id: 'ep', x: 580, y: 70, w: 104, h: 40, role: 'plain', title: 'epilogue', sub: 'O·inv_sum + LSE', titleSize: 10.5, subSize: 8 });
  nodes.push(q, kv, sg, as, sm, p, pv, ao, ep);
  body.push(q.svg, kv.svg, sg.svg, as.svg, sm.svg, p.svg, pv.svg, ao.svg, ep.svg);

  body.push(edge(q, sg, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'qs', arrow: false }));
  body.push(arrowHead(sg.left[0], sg.left[1], 1, 0));
  body.push(edge(kv, sg, { nodes, portFrom: kv.right, portTo: sg.bottom, pulse: true, dur: 1.3, delay: 0.2, uid: UID, eid: 'ks', arrow: false }));
  body.push(edge(sg, as, { nodes, portFrom: sg.bottom, portTo: as.top, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'sa', arrow: false }));
  body.push(arrowHead(as.top[0], as.top[1], 0, 1));
  body.push(edge(as, sm, { nodes, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'asm', arrow: false }));
  body.push(arrowHead(sm.left[0], sm.left[1], 1, 0));
  body.push(edge(sm, p, { nodes, portFrom: sm.bottom, portTo: p.top, pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: 'smp', arrow: false }));
  body.push(arrowHead(p.top[0], p.top[1], 0, 1));
  body.push(edge(p, pv, { nodes, pulse: true, dur: 1.2, delay: 1.4, uid: UID, eid: 'ppv', arrow: false }));
  body.push(arrowHead(pv.left[0], pv.left[1], 1, 0));
  body.push(edge(pv, ao, { nodes, portFrom: pv.top, portTo: ao.bottom, pulse: true, dur: 1.2, delay: 1.7, uid: UID, eid: 'pao', arrow: false }));
  body.push(arrowHead(ao.bottom[0], ao.bottom[1], 0, 1));
  body.push(edge(ao, ep, { nodes, portFrom: ao.top, portTo: ep.bottom, pulse: true, dur: 1.2, delay: 2.0, uid: UID, eid: 'aep', arrow: false }));
  body.push(arrowHead(ep.bottom[0], ep.bottom[1], 0, 1));
  // rescale 反馈：acc_o ← softmax（换基准乘）
  body.push(edge(ao, sm, { nodes, portFrom: ao.left, portTo: sm.right, pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'resc', arrow: false }));
  body.push(arrowHead(sm.right[0], sm.right[1], -1, 0));
  body.push(cap(560, 168, 'rescale', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  // V 转置供 PV：kv → pv 走底部 L 形
  const vpath = 'M 106 200 V 292 H 632 V 270';
  body.push(`<path class="dia-edge dash" d="${vpath}"/>`);
  body.push(pathPulse(vpath, { dur: 2.4, delay: 0.6 }));
  body.push(arrowHead(632, 270, 0, -1));
  body.push(cap(350, 286, 'V ldmatrix.trans（硬件转置，sVt 同址视图）', { mono: true, size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 322, 'Q outer：grid = n_m×B×H_q = 32×1×32 = 1024 CTA（seq 维变并行维）；KV inner 逆序（末块唯一需 mask，masking 2 迭代）', { size: 9.5 }));
  body.push(sunkBand(UID, 36, 332, 648, 26, 'gemm_rs：P 寄存器源（C→A 零移动）；warp 按 M 各 16 行，行统计量不出 warp（quad 2 条 shfl）'));
  body.push(sealCallout(36, 366, 648, 26, ['non-matmul 削减：sum 跨线程归约延后到 epilogue；终除变倒数乘；exp2 折 log2e 单条 FFMA + MUFU.EX2']));

  return scene(720, 406, body, { label: 'FA2 mainloop 环形数据流：Q 与 KV shared 喂 S GEMM 得 acc_s，softmax rescale 换基准，P 寄存器源喂 gemm_rs 累加 acc_o，rescale 反馈回 acc_o，epilogue 倒数乘加 LSE' }).svg();
}

/* ============================================================
 * 6.3 §5（afterHeading）— FA3 warp specialization + pingpong + SFU/TC
 * ============================================================ */
function fa3Pingpong(options = {}) {
  const layout = options.layout ?? 'desktop';
  const stateId = options.state ?? 'wg1-softmax';
  const d = computeFa3Phase(stateId);
  const mobile = layout === 'mobile';
  const body = [];

  // 估宽换行（CJK/全角=1em，ASCII=0.62em，空格/NBSP 0.32em）。
  // CJK 类用显式码点区间，绝不包含 ASCII 连字符/等号（旧范围误吞 '-' 会把
  // S-GEMM(n+1)+PV-GEMM(n)、wg_wait=-1、L352-355 拦腰拆行）。
  const CJK = /[\u2E80-\u9FFF\uF900-\uFAFF\uFF00-\uFFEF\u3000-\u303F\u2014\u2460-\u2473]/;
  // 代码标识符（含 - = + / ( ) . 与 NBSP）整体原子，不在内部断行。
  const IDENT = /[A-Za-z0-9_][A-Za-z0-9_+\-=/().\u00A0]*/y;
  const NBSP = '\u00A0';
  const wrap = (text, size, budget) => {
    // 数字+单位用 NBSP glue 成不可拆整体。
    const glued = text.replace(/(\d)\s+(KiB|regs\/thread|regs|ns|B|%)/g, `$1${NBSP}$2`);
    const widthOf = (s) => [...s].reduce((w, ch) => w + (CJK.test(ch) ? size : ch === ' ' || ch === NBSP ? size * 0.32 : size * 0.62), 0);
    const units = [];
    glued.split(' ').forEach((word, wi) => {
      const sep = wi === 0 ? '' : ' ';
      if (!word) return;
      if (!CJK.test(word)) { units.push({ text: word, sep }); return; }
      let first = true; let pos = 0;
      const push = (t) => { units.push({ text: t, sep: first ? sep : '' }); first = false; };
      while (pos < word.length) {
        const ch = word[pos];
        if (CJK.test(ch)) {
          if (ch === '—') { let j = pos; while (word[j] === '—') j += 1; push(word.slice(pos, j)); pos = j; }
          else { push(ch); pos += 1; }
        } else {
          IDENT.lastIndex = pos;
          const m = IDENT.exec(word);
          if (m && m.index === pos && m[0]) { push(m[0]); pos += m[0].length; }
          else { push(ch); pos += 1; }
        }
      }
    });
    const lines = []; let line = '';
    for (const u of units) {
      const candidate = line ? line + u.sep + u.text : u.text;
      // 闭标点不独行（CJK 行首禁则）：超宽也挂在上行末。
      const hanging = /^[。，、；：？！）》」』%]$/.test(u.text);
      if (line && widthOf(candidate) > budget && !hanging) { lines.push(line); line = u.text; } else line = candidate;
    }
    if (line) lines.push(line);
    return lines;
  };

  // 字号下限：desktop 14px（641–697px 视口 720 viewBox 压到 ~0.816×，14×0.816≈11.4≥11）；
  // mobile 11px（390px 视口 ~1.0×）。figure-scoped，不动共享学习图 CSS。
  const S = mobile ? 11 : 14;
  const lineH = mobile ? 16 : 20;
  const W = mobile ? 320 : 720;
  const mx = mobile ? 8 : 36;
  const usable = W - mx * 2;
  const labelW = mobile ? 44 : 104;
  const cellX = mx + labelW;
  const cellW = usable - labelW - (mobile ? 4 : 8);
  const gap = mobile ? 6 : 8;
  const rowH = mobile ? 46 : 54;

  // 空闲段斜纹（secondary encoding，非仅颜色）；id 由 emitter 按 state/layout 命名空间化。
  body.push('<defs><pattern id="g6i-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">' +
    '<line x1="0" y1="0" x2="0" y2="6" stroke="var(--fig-plain-stroke)" stroke-width="2.5"/></pattern></defs>');

  const unitStyle = {
    tc: ['var(--fig-attn-fill-strong)', 'var(--fig-attn-stroke-strong)'],
    sfu: ['var(--fig-norm-fill-strong)', 'var(--fig-norm-stroke-strong)'],
    tma: ['var(--fig-proj-fill-strong)', 'var(--fig-proj-stroke)'],
    idle: ['var(--fig-plain-fill)', 'var(--fig-plain-stroke)'],
  };
  const unitDisp = { tc: 'TC', sfu: 'SFU', tma: 'TMA', idle: '空闲' };
  const operand = (cell) => cell.unit === 'idle' ? (cell.detail ?? '') : cell.label.replace(/^(TC|SFU|TMA)\s*/, '');

  let y = mobile ? 20 : 26;
  body.push(cap(mx, y, mobile ? 'FA3 pingpong：TC/SFU 相位交错' : 'FA3 pingpong：同一时刻一个 MMA WG 做 SFU，另一个占 TC（单份 TC）', { size: S, color: 'var(--ink-soft)', weight: '650' }));

  // ---- 对齐泳道网格 ----
  const gridTop = y + (mobile ? 16 : 18);
  const headerY = gridTop + (mobile ? 14 : 18);
  const rowStart = gridTop + (mobile ? 24 : 28);
  const n = d.columns.length;
  const proportional = d.id === 'serial';
  const sumNs = d.columns.reduce((s, c) => s + (c.ns ?? 0), 0);
  const colW = [];
  for (let i = 0; i < n; i += 1) {
    colW.push(proportional ? (cellW - (n - 1) * gap) * (d.columns[i].ns / sumNs) : (cellW - (n - 1) * gap) / n);
  }
  const colX = []; let cx = cellX;
  for (let i = 0; i < n; i += 1) { colX.push(cx); cx += colW[i] + gap; }

  body.push(`<rect x="${mx}" y="${gridTop}" width="${usable}" height="${rowStart + 3 * rowH - gridTop}" rx="${mobile ? 10 : 14}" fill="var(--fig-paper-raised)" stroke="var(--rule)" stroke-width="1.1"/>`);
  d.columns.forEach((col, i) => {
    // mobile 窄列（serial 按 ns 比例）表头只放相位名，ns 在计时条直标，避免贴边溢出。
    const head = (!mobile && col.ns) ? `${col.label} · ${col.ns.toFixed(1)} ns` : col.label;
    body.push(cap(colX[i] + colW[i] / 2, headerY, head, { size: S, anchor: 'middle', color: 'var(--ink-faint)', weight: '650' }));
  });
  d.lanes.forEach((lane, r) => {
    const rowTop = rowStart + r * rowH;
    const lab = mobile ? lane.wg : `${lane.wg} ${lane.role === 'load' ? '装载' : 'MMA'}`;
    body.push(cap(mx + (mobile ? 6 : 12), rowTop + (rowH - 8) / 2 + 5, lab, { size: S, color: 'var(--ink-soft)', weight: '650' }));
    lane.cells.forEach((cell, i) => {
      const [fill, stroke] = unitStyle[cell.unit];
      const h = rowH - 8;
      if (cell.unit === 'idle') {
        body.push(`<rect x="${colX[i].toFixed(1)}" y="${rowTop}" width="${colW[i].toFixed(1)}" height="${h}" rx="6" fill="url(#g6i-hatch)" stroke="${stroke}" stroke-width="1.2" stroke-dasharray="4 3"/>`);
      } else {
        body.push(`<rect x="${colX[i].toFixed(1)}" y="${rowTop}" width="${colW[i].toFixed(1)}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-width="1.2"/>`);
      }
      const line1 = mobile ? unitDisp[cell.unit] : cell.label;
      const line2 = mobile ? operand(cell) : (cell.ns ? `${cell.ns.toFixed(1)} ns` : (cell.detail ?? ''));
      body.push(cap(colX[i] + colW[i] / 2, rowTop + (mobile ? 18 : 21), line1, { size: S, anchor: 'middle', color: 'var(--ink)', weight: '650' }));
      // 子标用 --ink（非 ink-soft）：dark 下 ink-soft 对 norm/attn strong 填充不足 4.5:1。
      if (line2) body.push(cap(colX[i] + colW[i] / 2, rowTop + (mobile ? 34 : 41), line2, { mono: !!cell.ns, size: S, anchor: 'middle', color: 'var(--ink)' }));
    });
  });
  y = rowStart + 3 * rowH;

  // ---- TC（单份）占用条：每列标明哪个 WG 占 TC，杜绝两 WG 同占一条 TC ----
  const stripY = y + (mobile ? 16 : 18);
  body.push(cap(mx, stripY, 'TC（单份）占用', { size: S, color: 'var(--ink-faint)' }));
  d.columns.forEach((col, i) => {
    const holder = d.lanes.find((l) => l.role === 'mma' && l.cells[i].unit === 'tc');
    const badge = holder ? `${holder.wg} 占 TC` : 'TC 空闲';
    body.push(cap(colX[i] + colW[i] / 2, stripY, badge, { size: S, anchor: 'middle', color: holder ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: '650' }));
  });
  y = stripY;

  // ---- SFU/TC 计时条（宽度按 ns 比例，直标）----
  const barY = y + (mobile ? 22 : 24);
  const maxBarW = mobile ? 176 : 380;
  const sfuW = maxBarW * d.sfuNs / d.tcNs;
  body.push(`<rect x="${mx}" y="${barY}" width="${sfuW.toFixed(1)}" height="${mobile ? 14 : 16}" rx="3" fill="var(--fig-norm-stroke-strong)"/>`);
  body.push(cap(mx + sfuW + 8, barY + (mobile ? 11 : 12), `SFU ${d.sfuNs.toFixed(1)} ns`, { mono: true, size: S, color: 'var(--ink-soft)' }));
  body.push(`<rect x="${mx}" y="${barY + (mobile ? 22 : 24)}" width="${maxBarW}" height="${mobile ? 14 : 16}" rx="3" fill="var(--fig-attn-stroke-strong)"/>`);
  body.push(cap(mx + maxBarW + 8, barY + (mobile ? 33 : 36), `TC ${d.tcNs.toFixed(1)} ns`, { mono: true, size: S, color: 'var(--ink-soft)' }));
  y = barY + (mobile ? 36 : 40);

  // ---- 串行教学上限 vs 外部报告（对照，非新测量）----
  const compText = `本教学设定串行上限 ${d.serialCeiling}% < 外部报告 ${d.reportedUtil}%（740/989.5，对照非新测量）—— 重叠是必需，不是打磨。`;
  const compLines = wrap(compText, S, usable - 24);
  const compY = y + (mobile ? 14 : 16);
  const compH = compLines.length * lineH + (mobile ? 12 : 14);
  body.push(`<rect x="${mx}" y="${compY}" width="${usable}" height="${compH}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  compLines.forEach((line, i) => body.push(cap(mx + 12, compY + (mobile ? 17 : 20) + i * lineH, line, { size: S, color: 'var(--seal-deep)', weight: '650' })));
  y = compY + compH;

  // ---- IntraWGOverlap vs UseSchedulerBarrier：两个名字管两件事，勿混 ----
  const notes = [
    'IntraWGOverlap（bool 模板参数）：WG 内 fwd_step 发 S-GEMM(n)+PV-GEMM(n+1)（wg_wait=-1）后做 softmax(n) —— WG 内再藏一层',
    'UseSchedulerBarrier（门控式 L352-355）：管 WG 间 named barrier token 环（warp_scheduler_barrier_sync/arrive）是否启用 —— 与 IntraWGOverlap 两件事',
  ];
  y += mobile ? 14 : 16;
  for (const note of notes) {
    const lines = wrap(note, S, usable);
    lines.forEach((line, i) => body.push(cap(mx, y + (mobile ? 12 : 14) + i * lineH, line, { size: S, color: 'var(--ink-faint)' })));
    y += lines.length * lineH + (mobile ? 6 : 8);
  }

  // ---- 本态文字等价（来自共享 compute 的 summary）----
  y += mobile ? 6 : 8;
  const sumLines = wrap(d.summary, S, usable);
  sumLines.forEach((line, i) => body.push(cap(mx, y + (mobile ? 12 : 14) + i * lineH, line, { size: S, color: 'var(--ink-soft)' })));
  y += sumLines.length * lineH + (mobile ? 16 : 20);

  const laneDesc = d.lanes.map((l) => `${l.wg} ${l.cells.map((c) => unitDisp[c.unit]).join('/')}`).join('，');
  return scene(W, Math.ceil(y), body, {
    label: `FA3 相位步进（${d.id}）：${laneDesc}。SFU ${d.sfuNs.toFixed(1)} ns 对 TC ${d.tcNs.toFixed(1)} ns（SFU/TC ${d.sfuTcPct}%），本教学设定串行上限 ${d.serialCeiling}% < 外部报告 ${d.reportedUtil}%（740/989.5，对照）。IntraWGOverlap 管 WG 内流水，UseSchedulerBarrier 管 WG 间 token 环。`,
  }).svg();
}

/* ============================================================
 * 6.3 §6（afterHeading）— 精确 HBM 流量 + GQA 共享 + 定理核对（新增）
 * ============================================================ */
function faTraffic() {
  const UID = 'g6r';
  const body = [];
  body.push(gradDefs(UID, [['mem', '#f7edde', '#f0e1c8'], ['comp', '#ecf2ec', '#dfe9df'], ['naive', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'KV 被每个 Q 块重读：GQA 共享一项就把 bound 从 memory 翻到 compute', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, 'causal 单头 KV 装载 1056 块/列（命题 2，T=4096、T_M/T_N=2）；全 kernel HBM 流量：', { size: 9.5, color: 'var(--ink-faint)' }));

  const rows = [
    ['无共享 σ=1', 1174.93, 'mem', 'I=117 · memory-bound'],
    ['GQA 完美共享 σ=4', 344.46, 'comp', 'I=399 · compute-bound'],
    ['naive（S/P 物化）', 2281.70, 'naive', 'I=60 · memory-bound'],
  ];
  rows.forEach(([name, v, g, note], i) => {
    const y = 64 + i * 40;
    body.push(cap(180, y + 12, name, { size: 10, anchor: 'end', color: i === 1 ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="190" y="${y}" width="${v / 2281.70 * 260}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(190 + v / 2281.70 * 260 + 8, y + 12, `${v.toFixed(2)} MB`, { mono: true, size: 9.5 }));
    body.push(cap(560, y + 12, note, { size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(sunkBand(UID, 36, 196, 648, 26, 'FA（共享）比 naive 省 6.62×，FLOPs 一分未省；算力地板 138.9 μs，带宽侧共享 102.8 μs / 无共享 350.5 μs'));
  body.push(cap(36, 244, '与 IO 定理核对：定理给阶 O(T²d²/M_SRAM)，register 绑定使 T_M=128 只有最优 tile 908 的 1/7.1 → 精确 KV 项是定理直接代入的 14.2 倍', { size: 9.5 }));
  body.push(sealCallout(36, 256, 648, 40, ['定理没出错，它的最优 tile 假设在 GPU 上不可达 —— 预算推导补上「可达 tile」这一环；', 'split-KV 归约占比 η=2.76%（T=4096，反比 T）：短 KV 切 split 的归约开销不可忽略']));

  return scene(720, 310, body, { label: 'FA2 精确 HBM 流量：无共享 1174.93 MB memory-bound，GQA 共享 344.46 MB compute-bound，naive 2281.70 MB，省 6.62 倍；register 绑定使精确 KV 项是 IO 定理直接代入的 14.2 倍' }).svg();
}

/* ============================================================
 * 6.3 §7（afterHeading）— FA4 非对称缩放（新增）
 * ============================================================ */
function fa4Asym() {
  const UID = 'g6s';
  const body = [];
  body.push(gradDefs(UID, [['h100', '#ecf2ec', '#dfe9df'], ['b200', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'Blackwell 非对称缩放：TC 吞吐翻倍，SFU/shared 带宽慢涨或不涨 —— softmax 反超 TC，pingpong 藏不住', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, 'SFU 时间 / TC 时间（每 KV tile，芯片级峰值比）：', { size: 10 }));
  body.push(cap(150, 77, 'H100', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="66" width="${50 * 3}" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(160 + 50 * 3 + 8, 77, '50% —— pingpong 可藏', { size: 9.5 }));
  body.push(cap(150, 101, 'B200', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="90" width="${113.7 * 3}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 113.7 * 3 + 8, 101, '113.7% —— 反超', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 124, 'TC 2.274×（2250/989.5）而 SFU 不涨 → 比值 0.5×2.274≈1.137；两条管线一样长，交错无空档可填', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 152, 'FA4 三条对策：', { size: 10 }));
  const cards = [
    ['warm', 36, 'TMEM 解除寄存器约束', 'tcgen05 累加器驻 TMEM 256 KB/CTA', '大 tile 抬 shared 复用'],
    ['warm', 252, '软件仿真 exp', '8 FFMA=0.0625 cycle 持平 SFU', '须 4 FFMA=0.03125 才更便宜'],
    ['warm', 468, '条件 rescale', 'max 未变（scale=1）时', '跳过 acc_o 乘法'],
  ];
  cards.forEach(([g, x, t, s1, s2]) => {
    body.push(gradCard(UID, g, x, 164, 200, 70, '#cbb98d'));
    body.push(`<text class="dia-title" x="${x + 14}" y="186" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="204" font-size="8.5">${s1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="220" font-size="8.5">${s2}</text>`);
  });

  body.push(sealCallout(36, 248, 648, 26, ['收益必须来自「更便宜」不是「等成本搬运」：8× 吞吐差被 8 条指令吃掉净收益为零，三者合力才解比值超 100% 的瓶颈']));

  return scene(720, 288, body, { label: 'FA4 非对称缩放：H100 SFU 比 TC 50% 到 B200 113.7% 反超，pingpong 藏不住；三对策 TMEM 解除寄存器约束大 tile 软件 exp 条件 rescale' }).svg();
}

/* ============================================================
 * 6.4 §2（block 0）— MLA seesaw 双 WG 数据流
 * ============================================================ */
function mlaSeesaw() {
  const UID = 'g6j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'MLA seesaw：单输出竖切 O_L/O_R + 双 KV block 跷跷板 —— FA3 双输出 pingpong 在 d_v=512 放不下', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sealCallout(36, 36, 648, 26, ['输出 64×512 fp32 = 32768 regs = R_file/2 → 每 SM 仅一份输出；竖切 O_L/O_R 各 64×256 = 16384 regs，两 WG 各持一半']));

  const k0 = node({ id: 'k0', x: 36, y: 76, w: 150, h: 40, role: 'cache', title: 'K0（64×576）', sub: '9 份 TMA 逐份启动 GEMM', titleSize: 10.5, subSize: 8 });
  const k1 = node({ id: 'k1', x: 216, y: 76, w: 150, h: 40, role: 'cache', title: 'K1（64×576）', sub: '9 份 TMA（576/64=9）', titleSize: 10.5, subSize: 8 });
  const m = node({ id: 'm', x: 420, y: 76, w: 120, h: 40, role: 'attn', title: 'running max m', sub: '两 WG 共享', titleSize: 10.5, subSize: 8 });
  nodes.push(k0, k1, m); body.push(k0.svg, k1.svg, m.svg);
  body.push(cap(560, 92, 'V0/V1 = K 同源，不另装载', { size: 8.5 }));
  body.push(cap(560, 106, 'latent 512 列视图（8×64）', { size: 8.5 }));
  body.push(cap(560, 120, '视图竖切 V0L/V0R/V1L/V1R', { size: 8.5 }));

  body.push(zone({ x: 36, y: 132, w: 300, h: 100 }));
  body.push(cap(52, 226, 'WG0（持 O_L 64×256）', { mono: true, size: 10.5, color: 'var(--ink-faint)' }));
  const c0 = node({ id: 'c0', x: 52, y: 158, w: 130, h: 40, role: 'proj', title: 'p0 = q·K0ᵀ', sub: 'exp(p0−m_new0)', mono: true, titleSize: 10, subSize: 8 });
  const c1 = node({ id: 'c1', x: 196, y: 158, w: 124, h: 40, role: 'attn', title: 'O_L 更新', sub: '+p0·V0L · rescale(s0)', titleSize: 10, subSize: 7.5 });
  nodes.push(c0, c1); body.push(c0.svg, c1.svg);
  body.push(edge(c0, c1, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'c', arrow: false }));
  body.push(arrowHead(c1.left[0], c1.left[1], 1, 0));

  body.push(zone({ x: 384, y: 132, w: 300, h: 100 }));
  body.push(cap(400, 226, 'WG1（持 O_R 64×256）', { mono: true, size: 10.5, color: 'var(--ink-faint)' }));
  const d0 = node({ id: 'd0', x: 400, y: 158, w: 130, h: 40, role: 'proj', title: 'p1 = q·K1ᵀ', sub: 'exp(p1−m_new1)', mono: true, titleSize: 10, subSize: 8 });
  const d1 = node({ id: 'd1', x: 544, y: 158, w: 124, h: 40, role: 'attn', title: 'O_R 更新', sub: '+p1·V1R · rescale(s0·s1)', titleSize: 10, subSize: 7.5 });
  nodes.push(d0, d1); body.push(d0.svg, d1.svg);
  body.push(edge(d0, d1, { nodes, pulse: true, dur: 1.2, delay: 0.7, uid: UID, eid: 'd', arrow: false }));
  body.push(arrowHead(d1.left[0], d1.left[1], 1, 0));

  body.push(edge(k0, c0, { nodes, portFrom: k0.bottom, portTo: c0.top, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'kc', arrow: false }));
  body.push(edge(k1, d0, { nodes, portFrom: k1.bottom, portTo: d0.top, pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 'kd', arrow: false }));
  body.push(edge(m, c0, { nodes, portFrom: m.bottom, portTo: c0.top, dash: true, dur: 1.4, delay: 0.5, uid: UID, eid: 'mc', arrow: false }));
  body.push(edge(m, d0, { nodes, portFrom: m.bottom, portTo: d0.top, dash: true, pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'md', arrow: false }));

  // 跨 WG 更新
  body.push(zone({ x: 36, y: 252, w: 648, h: 80, label: '跨 WG 更新（seesaw 核心：用对方的 p 补自己半区）' }));
  const p0 = node({ id: 'p0', x: 60, y: 280, w: 70, h: 30, role: 'proj', title: 'p0', mono: true, titleSize: 10 });
  const or = node({ id: 'or', x: 200, y: 280, w: 80, h: 30, role: 'attn', title: 'O_R', mono: true, titleSize: 10 });
  const p1 = node({ id: 'p1', x: 400, y: 280, w: 70, h: 30, role: 'proj', title: 'p1', mono: true, titleSize: 10 });
  const ol = node({ id: 'ol', x: 540, y: 280, w: 80, h: 30, role: 'attn', title: 'O_L', mono: true, titleSize: 10 });
  nodes.push(p0, or, p1, ol); body.push(p0.svg, or.svg, p1.svg, ol.svg);
  body.push(edge(p0, or, { nodes, pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'x1', arrow: false }));
  body.push(arrowHead(or.left[0], or.left[1], 1, 0));
  body.push(cap(165, 324, '·V0R（WG1 用 WG0 p0）', { size: 8, anchor: 'middle' }));
  body.push(edge(p1, ol, { nodes, pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'x2', arrow: false }));
  body.push(arrowHead(ol.left[0], ol.left[1], 1, 0));
  body.push(cap(505, 324, '·V1L（WG0 用 WG1 p1）', { size: 8, anchor: 'middle' }));

  body.push(cap(36, 354, '重叠：WG0 做 softmax/rescale（CUDA/SFU）时 WG1 占 TC，反之亦然；半区 rescale 因子 = 自上次更新以来全部 max 位移累积（O_R 为两 scale 之积）', { size: 9.5 }));
  body.push(sealCallout(36, 364, 648, 26, ['正确性 = online softmax 不变量按半区维护（deep-dive：mathematically equivalent to FlashAttention’s online softmax algorithm）']));
  body.push(cap(36, 408, 'EVICT_FIRST（decode 每 KV block 单 CTA 消费、无跨 CTA 复用）对照 FA3 EVICT_LAST —— cache hint 跟复用结构走', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 422, body, { label: 'MLA seesaw 双 warpgroup：K0 K1 各九份 TMA，WG0 算 p0 更新 O_L，WG1 算 p1 更新 O_R，共享 running max，跨 WG 用对方 p 补半区 O_R 加 p0 V0R 与 O_L 加 p1 V1L' }).svg();
}

/* ============================================================
 * 6.4 §3（afterHeading）— GQA head 共享 / PackGQA（新增）
 * ============================================================ */
function gqaPack() {
  const UID = 'g6t';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'GQA 不打包时同一份 KV 要付 g 遍读；PackGQA 把 g 个 head 打包进一个 Q tile，读一遍服务 g 行', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 48, 316, 96, '#cf9d92'));
  body.push(cap(52, 70, '不打包', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(336, 70, '67.1 MB', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(52, 92, '32 个 CTA 各读一遍全量 KV', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="104" width="284" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(52, 134, 'g=4 个 query head 的 CTA 读同一段 K/V', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 368, 48, 316, 96, '#a9bfa9'));
  body.push(cap(384, 70, 'PackGQA（decode）', { size: 11, weight: '650' }));
  body.push(cap(668, 70, '16.8 MB', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(384, 92, '8 个 CTA 各读一遍（g 行 Q tile）', { size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="384" y="104" width="${284 / 4}" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(384, 134, '流量恰为 1/4，命题 1 的界精确成立', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkBand(UID, 36, 162, 648, 26, 'I_GQA = 2g/bytes = 4（memory-bound，杠杆在带宽）对 I_MLA = 241.8（compute 边缘，杠杆在 TC）—— 几何定杠杆'));
  body.push(cap(36, 210, 'MQA 是 g=H_q 的极端（H_kv=1）；causal prefill 打包把 token 粒度变细，KV 重读次数近似守恒，收益主要在 decode 侧', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 224, body, { label: 'GQA head 共享：不打包 32 CTA 各读一遍 67.1 MB，PackGQA 8 CTA 读一遍 16.8 MB 恰四分之一；I_GQA 4 memory 对 I_MLA 241.8 compute 边缘几何定杠杆' }).svg();
}

/* ============================================================
 * 6.4 §4（afterHeading）— paged attention：block table gather
 * ============================================================ */
function pagedGather() {
  const UID = 'g6k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'paged gather：逻辑连续不变、物理散落经块表翻译 —— 代价在页表读取与跳转粒度，不在页内', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'slot(t) = bt[⌊t/b⌋]·b + r(t)（r = t mod b）', { mono: true, size: 10.5 }));

  const log = [0, 1, 2].map((i) => {
    const n = node({ id: `lg${i}`, x: 36 + i * 220, y: 64, w: 200, h: 30, role: 'data', title: `逻辑块${i}（t ${i * 64}..${i * 64 + 63}）`, mono: true, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  const bt = [0, 2, 1].map((p, i) => {
    const n = node({ id: `bt${i}`, x: 36 + i * 220, y: 120, w: 200, h: 30, role: 'op', title: `bt[${i}] = ${p}`, mono: true, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  const phys = [0, 2, 1].map((p, i) => {
    const n = node({ id: `ph${p}`, x: 36 + i * 220, y: 180, w: 200, h: 40, role: 'cache', title: `物理页${p}`, sub: 'b=64 token×d_head 连续 · 16B 满 sector', titleSize: 9.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(log[i], bt[i], { nodes, portFrom: log[i].bottom, portTo: bt[i].top, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `lb${i}`, arrow: false }));
    body.push(arrowHead(bt[i].top[0], bt[i].top[1], 0, 1));
    body.push(edge(bt[i], phys[i], { nodes, portFrom: bt[i].bottom, portTo: phys[i].top, pulse: true, dur: 1.2, delay: 0.4 + i * 0.3, uid: UID, eid: `bp${i}`, arrow: false }));
    body.push(arrowHead(phys[i].top[0], phys[i].top[1], 0, 1));
  }
  body.push(cap(360, 236, '逻辑序 0,1,2 → 物理序 0,2,1（散落）；页内连续满 sector、页间跳转是新的一段连续流', { size: 9, anchor: 'middle' }));

  body.push(cap(36, 262, 'b=64/H_kv=8/d_head=128/bf16：一页 128 KiB（NHD 全头），单 head slice 16 KiB（HND）；块表 T/b int32 = 256 B 驻 L2 无压力', { size: 9.5 }));
  body.push(sunkBand(UID, 36, 272, 648, 26, 'TMA per-page（页尺寸对齐）对 cp.async gather（PagedKVNonTMA → PipelineAsync 线程 arrive 计数）'));
  body.push(sealCallout(36, 306, 648, 26, ['PagedKV 地址状态吃寄存器 → FP8 headdim>192 禁 IntraWGOverlap —— 6.3 命题 1 预算在 paged 路径更紧']));

  return scene(720, 346, body, { label: 'paged gather：逻辑块经块表 bt 翻译到散落物理页，页内连续满 sector 页间跳转，TMA per-page 对 cp.async gather 两路' }).svg();
}

/* ============================================================
 * 6.4 §5（afterHeading）— DSA indexer 瓶颈搬家（新增）
 * ============================================================ */
function dsaIndexer() {
  const UID = 'g6u';
  const body = [];
  body.push(gradDefs(UID, [['main', '#ecf2ec', '#dfe9df'], ['idx', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'DSA 稀疏化后主路只读 0.39% 的行 —— 带宽瓶颈从主 KV 搬到 indexer K', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '选择链：indexer 全历史打分（MQA logits GEMV）→ block max 预选 → DeepSelect top-k（K_top=512）→ 主路只 gather 选中行', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 76, '每步读取量（V4.1，40 层）：', { size: 10 }));
  body.push(cap(180, 101, '主路 FP8 生产', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="190" y="90" width="${10.3 / 1250 * 360}" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(190 + 10.3 / 1250 * 360 + 8, 101, '10.3 MiB（512 行×528 B）', { mono: true, size: 9 }));
  body.push(cap(180, 125, 'indexer bf16', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="190" y="114" width="360" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(190 + 360 + 8, 125, '1.25 GiB', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 148, 'indexer 读全量 T 行（d_I=128），主路只读选中 512 行（264 KiB/请求/层，对全量 131072 行的 0.39%）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sunkBand(UID, 36, 162, 648, 26, '比值须钉设定：bf16 indexer = 124× FP8 生产主路；生产 MXFP4 indexer（约 340 MiB）约 33×'));
  body.push(sealCallout(36, 196, 648, 40, ['稀疏化把带宽瓶颈从主 KV 搬到 indexer K —— indexer 精度成为新杠杆（MXFP4 省 3.76×）；', '对 bf16 教学反事实主路（20 MiB）则为 64×，MXFP4 indexer 后仍 17×（inference 3.1 原计算设定）']));

  return scene(720, 250, body, { label: 'DSA indexer 瓶颈搬家：主路 FP8 生产 10.3 MiB 只读 0.39% 行，indexer bf16 1.25 GiB 为 124 倍，MXFP4 indexer 约 33 倍；indexer 精度成新杠杆' }).svg();
}

/* ============================================================
 * 6.4 §6（afterHeading）— split-KV merge（base-2 LSE）+ scheduler
 * ============================================================ */
function splitKvMerge() {
  const UID = 'g6l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'split-KV combine：各段 partial (O_i, LSE_i) 经 LSE 加权归约拼回完整输出 —— ⊕ 结合交换任意树形等价', { size: 12, color: 'var(--ink-soft)' }));

  const parts = [0, 1, 2, 3].map((i) => {
    const t = i === 3 ? '… (O_{S−1}, LSE_{S−1})' : `(O_${i}, LSE_${i})`;
    const n = node({ id: `p${i}`, x: 36 + i * 164, y: 64, w: 150, h: 40, role: 'data', title: t, mono: true, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  const m01 = node({ id: 'm01', x: 118, y: 130, w: 140, h: 36, role: 'op', title: 'merge ⊕', mono: true, titleSize: 10 });
  const m23 = node({ id: 'm23', x: 446, y: 130, w: 140, h: 36, role: 'op', title: 'merge ⊕', mono: true, titleSize: 10 });
  const mf = node({ id: 'mf', x: 282, y: 196, w: 160, h: 44, role: 'attn', title: 'O = Σw_i·O_i / Σw_i', sub: 'LSE = log2(Σw) + m', mono: true, titleSize: 10, subSize: 8 });
  nodes.push(m01, m23, mf); body.push(m01.svg, m23.svg, mf.svg);
  [[parts[0], m01], [parts[1], m01], [parts[2], m23], [parts[3], m23]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.2, delay: i * 0.2, uid: UID, eid: `pm${i}`, arrow: false }));
  });
  [[m01, mf], [m23, mf]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.2, delay: 0.8 + i * 0.2, uid: UID, eid: `mf${i}`, arrow: false }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });

  body.push(cap(36, 262, 'base-2：w_i = 2^{LSE_i−m}（m = max LSE）；ptx_exp2/ptx_log2 原生 SFU（与 FA2 exp2 同构）；vec 化 d_head 次 FMA', { size: 9.5 }));
  body.push(sunkBand(UID, 36, 272, 648, 26, '空态守卫：差 clamp 到 −inf（exp2 得 0）+ d_sum 守卫把 0/0 兜成 0 —— 两空 split 合并免 NaN，无特判分支'));
  body.push(sealCallout(36, 306, 648, 40, ['scheduler 二分：n_new = Σ⌈T_i/(b·c)⌉，n_new·H_kv ≤ G_max；例 c=5 页→13 段×8=104≤112，c=4→128 超限 → S=13', 'cascade 两级：共享前缀 + 独立后缀各算一遍再 MergeState —— 前缀 KV 读从 B 次降到每 query tile 一次；η=2.76%（T=4096）']));

  return scene(720, 360, body, { label: 'split-KV combine：S 段 partial O 与 LSE 两两 merge 成归约树得最终 O，base-2 LSE 加权，空态守卫，scheduler 二分约束 n_new 乘 H_kv 不超 G_max' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/01-low-precision-formats',
    replacesBlock: 0,
    title: '低精度格式位布局：s/e/m 比例 + 范围/ULP —— BF16 与 FP16 分配相反',
    svg: formatBitLayout,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/01-low-precision-formats',
    afterHeading: /^## 3\. /,
    title: 'FP32 累加：K=4096 误差界 2.44e-4，为输入量化误差 1/16–1/256，累加不是瓶颈',
    svg: fp32Accum,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/01-low-precision-formats',
    replacesBlock: 1,
    title: 'MX/NVFP4 块 scale：E8M0 对 UE4M3 粒度权衡（利用率 50.8% 对 90.4%）',
    svg: mxBlockScale,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/01-low-precision-formats',
    afterHeading: /^## 5\. /,
    title: '吞吐比 = 指令 k 几何比：H100 2×（k32/k16）、B200 4×（UMMA_K 64/16）',
    svg: throughputKRatio,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/01-low-precision-formats',
    afterHeading: /^## 6\. /,
    title: 'scale 三条消费路径：epilogue 全局 / 软件 mainloop 提升 / 硬件 block-scaling MMA',
    svg: scalePaths,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    replacesBlock: 0,
    title: '物化三遍 对 融合一遍：dequant 必须融合（物化比 bf16 慢 2.26×）',
    svg: materializeVsFused,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    replacesBlock: 1,
    title: 'Marlin mainloop：B 读完即逐出 / A/C 常驻 L2，dequant 在寄存器',
    svg: marlinMainloop,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    replacesBlock: 2,
    title: 'lop3 + magic-number：nibble OR 0x6400 尾数精确还原 n−8，无 I2F',
    svg: lop3Dequant,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    afterHeading: /^## 5\. /,
    title: 'dequant↔MMA 双管线重叠：B=16 落 25–50 MAC 预算内藏住，B>50 加速塌',
    svg: dualPipeline,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    afterHeading: /^## 6\. /,
    title: 'DeepGEMM 两级累加：段末乘 scale 提升 FP32；SM90 软件乘 / SM100 硬件消费',
    svg: deepgemmScaling,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/02-quantization-kernels',
    afterHeading: /^## 7\. /,
    title: 'grouped GEMM variable-M：contiguous offsets / masked GPU 计数跳无效块',
    svg: groupedGemm,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/03-flashattention-kernel',
    afterHeading: /^## 3\. /,
    title: 'tile 预算：shared 松（64/227 KB）/ register 紧（252/255）→ T_M=128',
    visibleTitle: 'tile 预算：Q/K/V shared 三份与每线程 register 两条上限',
    presentation: 'hero',
    svg: faTileBudget,
    learning: {
      kind: 'parameters',
      initial: 'tm128-tn64',
      states: faTileBudgetStates,
      compute: computeFaTileBudgetState,
      question: '增大 tile 会先撞哪条资源上限？',
    },
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/03-flashattention-kernel',
    replacesBlock: 0,
    title: 'FA2 mainloop：Q outer / KV inner 逆序 + 两 GEMM 夹 online rescale',
    presentation: 'support',
    svg: fa2Mainloop,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/03-flashattention-kernel',
    afterHeading: /^## 5\. /,
    title: 'FA3 pingpong：WG 间 TC/SFU 相位交错 —— 串行天花板 66.7% < 74.8%',
    visibleTitle: 'FA3 pingpong：WG 间 TC/SFU 相位交错 —— 本教学设定串行上限 66.7% < 外部报告 74.8%',
    presentation: 'hero',
    svg: fa3Pingpong,
    learning: {
      kind: 'stepper',
      initial: 'wg1-softmax',
      states: fa3PhaseStates,
      compute: computeFa3Phase,
      question: '为什么串行执行到不了报告的 74.8%？',
    },
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/03-flashattention-kernel',
    afterHeading: /^## 6\. /,
    title: '精确 HBM 流量：GQA 共享 344.46 MB 翻 compute-bound，省 naive 6.62×；定理常数 14.2×',
    presentation: 'support',
    svg: faTraffic,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/03-flashattention-kernel',
    afterHeading: /^## 7\. /,
    title: 'FA4 非对称缩放：SFU/TC 50%→113.7% 反超 → TMEM 大 tile + 软件 exp + 条件 rescale',
    presentation: 'reference',
    svg: fa4Asym,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/04-attention-variant-kernels',
    replacesBlock: 0,
    title: 'MLA seesaw：单输出竖切 O_L/O_R + 双 KV block 跨 WG 更新（K 9 份 TMA）',
    svg: mlaSeesaw,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/04-attention-variant-kernels',
    afterHeading: /^## 3\. /,
    title: 'GQA head 共享：PackGQA 67.1→16.8 MB（1/4）；I_GQA=4 对 I_MLA=241.8 几何定杠杆',
    svg: gqaPack,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/04-attention-variant-kernels',
    afterHeading: /^## 4\. /,
    title: 'paged gather：块表翻译逻辑→物理散落页，页内连续 / 页间跳转',
    svg: pagedGather,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/04-attention-variant-kernels',
    afterHeading: /^## 5\. /,
    title: 'DSA indexer 瓶颈搬家：主路 10.3 MiB 对 indexer 1.25 GiB（124×），indexer 精度成新杠杆',
    svg: dsaIndexer,
  },
  {
    dim: 'gpu',
    slug: '06-low-precision-attention-kernels/04-attention-variant-kernels',
    afterHeading: /^## 6\. /,
    title: 'split-KV merge：base-2 LSE 加权归约树 + scheduler 二分 n_new·H_kv≤G_max',
    svg: splitKvMerge,
  },
];