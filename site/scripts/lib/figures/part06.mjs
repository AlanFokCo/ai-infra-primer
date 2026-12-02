// Part 6（06-vision-representations）场景图：替换各章无语言围栏 ASCII 块 + 主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs。
// 渐变卡 + feDropShadow 软阴影、暖→冷 ramp、朱砂 seal-wash callout、缓动 SMIL（calcMode spline）、
// sig-bar/sig-cell 生长、三层字级。脉冲渐变用页面级固定 PULSE_GRAD_ID（不自建 per-scene id）。
// 数字与措辞全部来自章节原文；reduced-motion 由 figure.css 兜底（dia-pulse/sig-* 隐藏或复位）。

import { scene, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;
const sealCallout = (x, y, w, text, h = 26, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });
const sumBar = (x, y, w, text, h = 26, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { mono: true, size, weight: '650', color: 'var(--ink)' });
// 缓动脉冲（spline 配速），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay = 0, dur = 1.8, r = 4) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})"><animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;
// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};
// 左名 / 右指标双栏卡
const statCard = (UID, g, x, y, w, h, stroke, name, sub, metric, msub, hot = false) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`;
  if (sub) s += `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9.5">${sub}</text>`;
  if (metric) s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`;
  if (msub) s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${msub}</text>`;
  return s;
};
const title = (t) => cap(36, 28, t, { size: 12.5, color: 'var(--ink-soft)' });

/* ============================================================
 * 6.1 §1 末（block 0）— ViT 全章数据流
 * ============================================================ */
function vitShapeFlow() {
  const UID = 'vf';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['proj', '#ecf0f6', '#dfe6ef'], ['norm', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('ViT 数据流：图像切格成 token，过双向 encoder，再读出一个向量（式 1–5）'));

  // 左：图像格点图标（4×4 代表 14×14，一格热 = 一个 patch）
  body.push(gradCard(UID, 'panel', 40, 60, 120, 130, '#cbb98d'));
  body.push(`<rect x="56" y="76" width="88" height="88" rx="4" fill="#f3f1ea" stroke="#c6c0af" stroke-width="1.1"/>`);
  for (let k = 1; k < 4; k++) {
    body.push(`<line x1="${56 + k * 22}" y1="76" x2="${56 + k * 22}" y2="164" stroke="var(--rule)" stroke-width="1"/>`);
    body.push(`<line x1="56" y1="${76 + k * 22}" x2="144" y2="${76 + k * 22}" stroke="var(--rule)" stroke-width="1"/>`);
  }
  body.push(`<rect class="dia-mx-hot" x="78" y="98" width="22" height="22" rx="3"/>`);
  body.push(cap(100, 182, '224 × 224 图像（4×4 示意）', { size: 9.5, anchor: 'middle' }));

  // 主链：六级 shape（渐变卡）
  const defs = [
    ['data', 60, 'x [B, H, W, C]'],
    ['data', 128, 'patches [B, N, p²C]'],
    ['data', 196, 'tokens [B, N, d]'],
    ['proj', 272, 'z₀ [B, N+1, d]'],
    ['proj', 348, 'z_L [B, N+1, d]'],
    ['norm', 424, 'y [B, d] → 任务头'],
  ];
  const pts = defs.map(([g, y, t]) => {
    body.push(gradCard(UID, g, 210, y, 230, 40, g === 'norm' ? '#a9bfa9' : g === 'proj' ? '#aebcd2' : '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="325" y="${y + 25}" text-anchor="middle" font-size="12">${t}</text>`);
    return [325, y, y + 40];
  });
  for (let i = 0; i < 5; i++) {
    const d = `M 325 ${pts[i][2]} V ${pts[i + 1][1]}`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`);
    body.push(easePulse(d, i * 0.3, 1.6));
    body.push(arrowHead(325, pts[i + 1][1], 0, 1));
  }
  body.push(edge([160, 120], [210, 80], { nodes: [], pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 'icon', arrow: false }));

  // 右侧注记
  const notes = [
    [110, '式 (1)：切成 (H/p)×(W/p) 网格', '每格 p×p×C · N = HW/p²（式 3）'],
    [178, '式 (2)：每格摊平过一个线性层', '≡ conv(k=p, s=p)（式 4）'],
    [254, 'prepend 一个可学 [CLS] 槽位', '+ 位置嵌入 P'],
    [330, '×L 个 block：全双向、无 mask', 'z′ = z + MHA(LN(z))；z ← z′ + MLP(LN(z′))'],
    [406, '读出（§2）', '第 0 行 / 均值 / attention pooling'],
  ];
  notes.forEach(([y, a, b]) => {
    body.push(`<line class="dia-edge" x1="440" y1="${y}" x2="458" y2="${y}"/>`);
    body.push(cap(466, y - 3, a, { size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(466, y + 11, b, { mono: true, size: 9, color: 'var(--ink-faint)' }));
  });

  body.push(sumBar(36, 474, 648, 'N = HW/p²：224/16 → 196（+CLS → 197）、336/14 → 576', 26, 10.5));
  body.push(sealCallout(36, 508, 648, 'p 减半 → token 数 ×4、attention 成本 ×16（投影与 FFN 项 ×4）', 26, 10));
  return scene(720, 546, body, { label: 'ViT 数据流：patchify 把图像切成 token 序列，加 CLS 与位置嵌入后过 L 层双向 encoder，读出为 y；p 减半 attention 成本乘 16' }).svg();
}

/* ============================================================
 * 6.1 §2（afterHeading）— 读出口三条路线
 * ============================================================ */
function clsReadout() {
  const UID = 'ro';
  const body = [gradDefs(UID, [['src', '#ecf0f6', '#dfe6ef'], ['a', '#f7edde', '#f0e1c8'], ['b', '#ecf2ec', '#dfe9df'], ['c', '#f5efe2', '#ece1cb']])];
  body.push(title('读出口三条路线：都从 z_L 汇总出一个 d 维向量'));

  body.push(statCard(UID, 'src', 36, 120, 160, 64, '#aebcd2', 'z_L', '[B, N+1, d]', 'encoder 输出', ''));
  const routes = [
    ['a', 56, '#cbb98d', '[CLS] 槽位', '取第 0 行再过 LN → y', '汇聚参数摊进 L 层 attention', '多付一个 token'],
    ['b', 138, '#a9bfa9', 'GAP 全局均值', 'y = (1/N) Σ z_L⁽ⁱ⁾', '零汇聚参数、等权重', 'CNN 时代标准读出'],
    ['c', 220, '#cbb98d', 'attention pooling', '可学 query 对 N 个 token', '做一次 cross-attention 读出', 'CLS 的集中式推广'],
  ];
  routes.forEach(([g, y, stroke, name, sub, m, msub]) => {
    body.push(statCard(UID, g, 300, y, 384, 64, stroke, name, sub, m, msub));
    const d = `M 196 152 C 250 152, 250 ${y + 32}, 300 ${y + 32}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(easePulse(d, 0.2 + y * 0.002, 1.8));
    body.push(arrowHead(300, y + 32, 1, 0));
  });

  body.push(cap(36, 300, '需要 dense 输出（分割/检测的逐 patch 特征）时绕过 pooling，直接取 z_L 的第 1 到 N 行', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 316, 648, '全双向、无 mask ⇒ 任何固定位置都能聚合全局，读出口是自由设计变量（文本 decoder 被 causal 固定在末位）', 26, 9.5));
  return scene(720, 356, body, { label: 'ViT 读出三条路线：CLS 取第 0 行、GAP 取均值、attention pooling 用可学 query，都输出一个 d 维向量；dense 输出绕过 pooling' }).svg();
}

/* ============================================================
 * 6.1 §3.3（afterHeading）— RoPE-2D 轴向旋转
 * ============================================================ */
function rope2dAxial() {
  const UID = 'rp';
  const body = [gradDefs(UID, [['h', '#f7edde', '#f0e1c8'], ['w', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('RoPE-2D：head 维切两半，前半按行坐标 h 旋转、后半按列坐标 w 旋转（式 7）'));

  // head 维通道条：两半
  body.push(cap(36, 62, '一个 head 的 d_k 个通道', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'h', 36, 72, 324, 40, '#cbb98d'));
  body.push(`<text class="dia-title" x="198" y="97" text-anchor="middle" font-size="12">前半 d_k/2：用 h 坐标旋转</text>`);
  body.push(gradCard(UID, 'w', 360, 72, 324, 40, '#aebcd2'));
  body.push(`<text class="dia-title" x="522" y="97" text-anchor="middle" font-size="12">后半 d_k/2：用 w 坐标旋转</text>`);
  body.push(cap(198, 130, 'R(hθ₀)…R(hθ_{d_k/4−1})', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(522, 130, 'R(wθ₀)…R(wθ_{d_k/4−1})', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 2D 网格：两个 patch 的相对位移
  body.push(gradCard(UID, 'panel', 36, 150, 300, 150, '#cbb98d'));
  body.push(cap(52, 172, 'patch 网格（h 行 · w 列）', { size: 9.5, color: 'var(--ink-faint)' }));
  const gx = 70, gy = 186, cs = 24;
  for (let i = 0; i < 4; i++) for (let j = 0; j < 5; j++) {
    body.push(`<rect x="${gx + j * cs}" y="${gy + i * cs}" width="${cs - 3}" height="${cs - 3}" rx="3" fill="#f3f1ea" stroke="var(--rule)" stroke-width="0.8"/>`);
  }
  body.push(`<rect class="dia-mx-hot" x="${gx + 1 * cs}" y="${gy + 1 * cs}" width="${cs - 3}" height="${cs - 3}" rx="3"/>`);
  body.push(`<rect class="dia-mx-warm" x="${gx + 3 * cs}" y="${gy + 2 * cs}" width="${cs - 3}" height="${cs - 3}" rx="3"/>`);
  body.push(cap(gx + 1 * cs + 10, gy + 1 * cs + 15, 'm', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(gx + 3 * cs + 10, gy + 2 * cs + 15, 'n', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(186, 292, 'Δh = h_n − h_m · Δw = w_n − w_m', { mono: true, size: 9.5, anchor: 'middle' }));

  // 内积不变性
  body.push(gradCard(UID, 'panel', 356, 150, 328, 150, '#aebcd2'));
  body.push(cap(372, 176, '内积只含两轴相对位移（式 8）', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(372, 206, '⟨R_{h_m,w_m} q, R_{h_n,w_n} k⟩', { mono: true, size: 11 }));
  body.push(cap(372, 228, '= ⟨q, R_{Δh,Δw} k⟩', { mono: true, size: 11, color: 'var(--seal-deep)' }));
  body.push(cap(372, 258, '「向右 2 格、向下 1 格」这类关系', { size: 9.5 }));
  body.push(cap(372, 274, '被直接固定在内积上', { size: 9.5 }));

  body.push(sealCallout(36, 316, 648, '代价：每轴只分到一半频率通道，单轴谱覆盖窄一线（与 2.5 §4.7 partial RoPE 相同）', 26, 9.5));
  body.push(cap(36, 360, '轴向分解对轴数不设限：8.2 的 M-RoPE 把同一构造扩到（时间、高度、宽度）多轴，式 (7)(8) 是它的二维原型', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 374, body, { label: 'RoPE-2D 轴向旋转：head 维前半按 h 旋转后半按 w 旋转，内积只含相对位移 Δh Δw；每轴半通道，是 M-RoPE 多轴的二维原型' }).svg();
}

/* ============================================================
 * 6.1 §5（afterHeading）— Swin window + shifted window
 * ============================================================ */
function swinWindows() {
  const UID = 'sw';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['win', '#f7edde', '#f0e1c8'], ['shift', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228']])];
  body.push(title('Swin：先在 M×M 窗口内做 attention，再移位半窗让跨窗信息流动（主档 M = 7）'));

  // 左：常规分窗（示意 4×4 窗 over 8×8 token）
  body.push(gradCard(UID, 'panel', 36, 52, 300, 176, '#cbb98d'));
  body.push(cap(52, 74, '第 l 层：常规分窗（示意 M = 4）', { size: 10, color: 'var(--ink-soft)' }));
  const gx = 60, gy = 86, cs = 16;
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    body.push(`<rect x="${gx + j * cs}" y="${gy + i * cs}" width="${cs - 2}" height="${cs - 2}" rx="2" fill="#f3f1ea" stroke="var(--rule)" stroke-width="0.6"/>`);
  }
  // 窗口边界（每 4×4 一窗）
  for (let a = 0; a < 2; a++) for (let b = 0; b < 2; b++) {
    body.push(`<rect x="${gx + b * 4 * cs - 1}" y="${gy + a * 4 * cs - 1}" width="${4 * cs}" height="${4 * cs}" rx="4" fill="none" stroke="#cbb98d" stroke-width="1.6"/>`);
  }
  body.push(cap(186, 244, 'attention 只在每窗内独立算', { size: 9.5, anchor: 'middle' }));

  // 右：移位分窗 + mask
  body.push(gradCard(UID, 'panel', 356, 52, 328, 176, '#aebcd2'));
  body.push(cap(372, 74, '第 l+1 层：整体滚动 (3,3) 重新分窗（示意 M = 4）', { size: 10, color: 'var(--ink-soft)' }));
  const hx = 380, hy = 86;
  for (let i = 0; i < 8; i++) for (let j = 0; j < 8; j++) {
    body.push(`<rect x="${hx + j * cs}" y="${hy + i * cs}" width="${cs - 2}" height="${cs - 2}" rx="2" fill="#f3f1ea" stroke="var(--rule)" stroke-width="0.6"/>`);
  }
  // 移位后的窗（滚动 (3,3) 的原坐标视图：新窗原点 −3 mod 4 = 1，虚线为跨边界补位）
  body.push(`<rect x="${hx + 1 * cs - 1}" y="${hy + 1 * cs - 1}" width="${4 * cs}" height="${4 * cs}" rx="4" fill="none" stroke="#aebcd2" stroke-width="1.6"/>`);
  body.push(`<rect x="${hx + 5 * cs - 1}" y="${hy + 1 * cs - 1}" width="${3 * cs}" height="${4 * cs}" rx="4" fill="none" stroke="#aebcd2" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(`<rect x="${hx + 1 * cs - 1}" y="${hy + 5 * cs - 1}" width="${4 * cs}" height="${3 * cs}" rx="4" fill="none" stroke="#aebcd2" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(cap(520, 224, '新窗原点落 (1,1)：−3 mod 4 = 1；虚线为跨边界补位', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(520, 244, '新窗横跨旧窗边界 → 信息跨窗流动', { size: 9.5, anchor: 'middle' }));

  // FLOPs 二次项对比条（比例：N² vs M²N，首 stage N=3136 M=7 → 1/64）
  body.push(cap(36, 262, '二次项对比（首 stage N = 3136、M = 7，投影项 8Nd² 不变）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 285, 'MSA 4N²d', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="274" width="400" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(568, 285, '基准 1', { mono: true, size: 9 }));
  body.push(cap(150, 309, 'W-MSA 4M²Nd', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="298" width="6.25" height="14" rx="3" fill="var(--seal)"/>`);
  body.push(cap(174, 309, '= 1/64（M²/N = 49/3136）；分辨率越高省得越多', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 330, '条长 ∝ 二次项 FLOPs（MSA 基准 400 px 对应 4N²d）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 344, 648, 'cyclic shift + 查表 mask：同旧窗配对不受影响，跨旧窗配对被 −∞ 清零（式 10）——移位分窗变成规则批量矩阵乘', 26, 9.5));
  return scene(720, 384, body, { label: 'Swin 窗口 attention：常规分窗只在窗内算，移位半窗加 cyclic shift 与查表 mask 让跨窗信息流动；二次项从 N 平方压到 M 平方 N，首 stage 缩到 1/64' }).svg();
}

/* ============================================================
 * 6.1 §6（afterHeading）— NaViT packing vs padding
 * ============================================================ */
function navitPack() {
  const UID = 'nv';
  const body = [gradDefs(UID, [['img', '#f7edde', '#f0e1c8'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(title('NaViT：多图打包进一条序列，用分块对角 mask 隔开，不再 padding 到统一尺寸'));

  // 两张图
  body.push(statCard(UID, 'img', 36, 56, 150, 52, '#cbb98d', '图 A', '196 token', '', ''));
  body.push(statCard(UID, 'img', 36, 120, 150, 52, '#cbb98d', '图 B', '576 token', '', ''));

  // padding 方案条（1152 槽位，380 虚耗）
  body.push(cap(220, 66, 'padding 到统一尺寸：2 × 576 = 1152 槽位', { size: 10, color: 'var(--ink-soft)' }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="220" y="74" width="464" height="20" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="222" y="76" width="310" height="16" rx="3" fill="url(#${UID}-img)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="532" y="76" width="150" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(377, 88, '有用 772', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(607, 88, 'padding 虚耗 380', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));

  // packing 方案条（772 槽位全有用）
  body.push(cap(220, 130, 'packing：196 + 576 = 772 槽位，全有用', { size: 10, color: 'var(--ink-soft)' }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="220" y="138" width="310" height="20" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="222" y="140" width="78" height="16" rx="3" fill="url(#${UID}-img)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.45" x="300" y="140" width="228" height="16" rx="3" fill="url(#${UID}-img)"/>`);
  body.push(cap(261, 152, 'A', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(414, 152, 'B', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(540, 152, '条长 ∝ 槽位数（1152 : 772）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 分块对角 mask 示意
  body.push(gradCard(UID, 'panel', 36, 196, 300, 130, '#cbb98d'));
  body.push(cap(52, 218, '分块对角 mask（式 11）', { size: 10, color: 'var(--ink-soft)' }));
  const mx = 60, my = 230, mc = 13;
  for (let i = 0; i < 6; i++) for (let j = 0; j < 6; j++) {
    const on = (i < 2 && j < 2) || (i >= 2 && j >= 2);
    body.push(`<rect class="${on ? 'dia-mx-on' : 'dia-mx-off'}" x="${mx + j * mc}" y="${my + i * mc}" width="${mc - 2}" height="${mc - 2}" rx="2"/>`);
  }
  body.push(cap(160, 252, '同图配对 = 0', { size: 9.5 }));
  body.push(cap(160, 270, '跨图配对 = −∞', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(160, 296, '位置坐标逐图从 0 重数', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 356, 196, 328, 130, '#a9bfa9'));
  body.push(cap(372, 218, '三个性质', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(372, 244, '· 单份权重支持任意分辨率/宽高比', { size: 9.5 }));
  body.push(cap(372, 266, '· 推理期分辨率-成本旋钮：token 线性降、', { size: 9.5 }));
  body.push(cap(384, 282, 'attention 平方降', { size: 9.5 }));
  body.push(cap(372, 304, '· 训练期可逐图随机丢 patch（token dropping）', { size: 9.5 }));

  body.push(sealCallout(36, 342, 648, 'attention 成本随槽位数平方下降，省下的全是 padding 虚耗；变长 mask 与 flash 系 varlen 接口结构相同（4.1）', 26, 9.5));
  return scene(720, 382, body, { label: 'NaViT packing：196 与 576 token 两图打包占 772 槽位，对照 padding 1152 槽位含 380 虚耗；分块对角 mask 按原图隔开，位置逐图重数' }).svg();
}

/* ============================================================
 * 6.1 §7（afterHeading）— SigLIP 逐对解耦 vs InfoNCE 行耦合
 * ============================================================ */
function siglipPairs() {
  const UID = 'sg';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('SigLIP：把 B² 个配对各自当独立二分类，梯度只看自己这一对'));

  // 左：InfoNCE 行耦合
  body.push(gradCard(UID, 'bad', 36, 52, 320, 190, '#cf9d92'));
  body.push(cap(52, 76, 'InfoNCE：行归一化耦合', { size: 11.5, weight: '650', color: 'var(--seal-deep)' }));
  const mx = 52, my = 90, mc = 16;
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    body.push(`<rect class="${i === 0 ? 'dia-mx-warm' : 'dia-mx-off'}" x="${mx + j * mc}" y="${my + i * mc}" width="${mc - 2}" height="${mc - 2}" rx="2"/>`);
  }
  body.push(cap(112, 104, '算第 i 行梯度', { size: 9.5 }));
  body.push(cap(112, 120, '要先看到整行', { size: 9.5 }));
  body.push(cap(52, 158, '∂L/∂ℓ_ij = (p_ij − δ_ij)/B', { mono: true, size: 10 }));
  body.push(cap(52, 178, 'p_ij 依赖第 i 行全部 logit', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 200, '分布式须先 all-gather 全 batch', { size: 9.5 }));
  body.push(cap(52, 218, 'batch 缩小 → 负样本池缩水', { size: 9.5 }));

  // 右：sigmoid 逐对独立
  body.push(gradCard(UID, 'ok', 376, 52, 308, 190, '#a9bfa9'));
  body.push(cap(392, 76, 'sigmoid：逐对可分解', { size: 11.5, weight: '650' }));
  body.push(`<rect class="dia-mx-hot" x="392" y="90" width="14" height="14" rx="2"/>`);
  body.push(cap(414, 102, '每一对 (i,j) 独立判「是否匹配」', { size: 9.5 }));
  body.push(cap(392, 130, '∂L/∂ℓ_ij = −z_ij σ(−z_ij ℓ_ij)/B', { mono: true, size: 9.5 }));
  body.push(cap(392, 152, '右端只含 (i,j) 自身，无跨样本项', { size: 9.5 }));
  body.push(cap(392, 176, '· loss 可任意分块累加', { size: 9.5 }));
  body.push(cap(392, 194, '· 显存与通信解耦', { size: 9.5 }));
  body.push(cap(392, 212, '· 小 batch 友好，也可继续放大', { size: 9.5 }));

  body.push(cap(36, 262, 'B² 个配对里只有 B 个正样本（正例率 1/B）；b = −10 负初始化把早期 logit 压向「不匹配」，避免正样本梯度被海量负样本淹没', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 282, 648, '免掉的是归一化耦合，不是相似度矩阵：B² 个内积一个不少，算力与 InfoNCE 同阶——省的是同步，不是 FLOPs', 26, 9.5));
  return scene(720, 322, body, { label: 'SigLIP 对照 InfoNCE：InfoNCE 行归一化需 all-gather 全 batch，sigmoid 逐对独立梯度只含自身，可分块累加、小 batch 友好；省同步不省 FLOPs' }).svg();
}

/* ============================================================
 * 6.2 §2.1（block 0）— CLIP 一次训练步数据流
 * ============================================================ */
function clipDualTower() {
  const UID = 'cf';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['norm', '#ecf2ec', '#dfe9df'], ['attn', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('一次训练步：双塔 → 相似度矩阵 S → 两个方向的 B 类分类（式 1–5）'));

  const lane = (y, tag, tower, tsub, proj, emb, eid0, dly) => {
    const xs = [[36, 96, 'data', tag, ''], [148, 104, 'op', tower, tsub], [268, 60, 'op', proj, ''], [344, 76, 'norm', '单位化', 'ℓ₂'], [436, 90, 'data', emb, '']];
    const pts = xs.map(([x, w, g, t, s]) => {
      body.push(gradCard(UID, g, x, y, w, 48, g === 'norm' ? '#a9bfa9' : g === 'data' ? '#cbb98d' : '#aebcd2'));
      body.push(`<text class="dia-title${g === 'data' || proj === t ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + (s ? 20 : 28)}" text-anchor="middle" font-size="11.5">${t}</text>`);
      if (s) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + 37}" text-anchor="middle" font-size="8.5">${s}</text>`);
      return [x, x + w, y + 24];
    });
    for (let i = 0; i < 4; i++) {
      body.push(edge([pts[i][1], pts[i][2]], [pts[i + 1][0], pts[i + 1][2]], { nodes: [], pulse: true, dur: 1.8, delay: dly + i * 0.15, uid: UID, eid: `${eid0}${i}` }));
    }
    return pts[4];
  };
  const V = lane(64, '图像 x₁..x_B', '视觉塔 f', 'ViT（6.1）', 'W_v', 'V [B, d]', 'a', 0);
  const T = lane(150, '文本 y₁..y_B', '文本塔 g', '[EOS] 读出', 'W_t', 'T [B, d]', 'b', 0.2);

  // 汇合：S
  body.push(gradCard(UID, 'attn', 560, 100, 124, 64, '#cf9d92'));
  body.push(`<text class="dia-title dia-mono" x="622" y="126" text-anchor="middle" font-size="12.5">S = VTᵀ/τ</text>`);
  body.push(`<text class="dia-sub" x="622" y="146" text-anchor="middle" font-size="9">[B, B] 一次矩阵乘</text>`);
  body.push(edge([526, 88], [560, 120], { nodes: [], pulse: true, dur: 2.0, delay: 0.8, uid: UID, eid: 'vs' }));
  body.push(edge([526, 174], [560, 144], { nodes: [], pulse: true, dur: 2.0, delay: 1.0, uid: UID, eid: 'ts' }));

  // batch 结构：对角正样本
  body.push(gradCard(UID, 'panel', 36, 232, 648, 150, '#cbb98d'));
  body.push(cap(52, 254, 'batch 结构即负样本供给（§2.1）', { size: 10, color: 'var(--ink-soft)' }));
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) {
    body.push(`<rect class="${i === j ? 'dia-mx-hot' : 'dia-mx-off'}" x="${52 + j * 18}" y="${266 + i * 18}" width="15" height="15" rx="3"/>`);
  }
  body.push(cap(52, 340, '对角 = 正样本（标签）', { size: 9.5 }));
  body.push(cap(52, 356, '同行/列其余 B−1 = 负样本', { size: 9.5 }));

  body.push(statCard(UID, 'op', 200, 264, 220, 50, '#aebcd2', '行 softmax + CE', 'image→text · 标签 = i', '', ''));
  body.push(statCard(UID, 'op', 440, 264, 220, 50, '#aebcd2', '列 softmax + CE', 'text→image · 标签 = j', '', ''));
  body.push(sumBar(200, 330, 460, 'L = ½ (L_i2t + L_t2i)：两方向共享同一 S', 26, 10.5));
  body.push(edge([622, 164], [420, 264], { nodes: [], pulse: true, dur: 2.2, delay: 1.2, uid: UID, eid: 'sr' }));
  body.push(edge([622, 164], [560, 264], { nodes: [], pulse: true, dur: 2.2, delay: 1.35, uid: UID, eid: 'sc' }));
  return scene(720, 398, body, { label: 'CLIP 训练步：双塔各自前向并单位化，相似度矩阵对角为正样本标签，行列两个 B 类交叉熵取平均，共享同一 S' }).svg();
}

/* ============================================================
 * 6.2 §2.3（afterHeading）— 吸引-排斥梯度分解
 * ============================================================ */
function contrastiveForces() {
  const UID = 'gf';
  const body = [gradDefs(UID, [['anchor', '#f7edde', '#f0e1c8'], ['pos', '#ecf2ec', '#dfe9df'], ['neg', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('对比梯度：anchor 被拉向正样本、被推开负样本，推力权重 = softmax 概率'));

  // anchor 居中
  body.push(gradCard(UID, 'anchor', 300, 130, 120, 52, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="360" y="161" text-anchor="middle" font-size="13">v_i（anchor）</text>`);
  // 正样本（左）
  body.push(gradCard(UID, 'pos', 60, 130, 130, 52, '#a9bfa9'));
  body.push(`<text class="dia-title dia-mono" x="125" y="152" text-anchor="middle" font-size="12">t_i 正样本</text>`);
  body.push(`<text class="dia-sub" x="125" y="170" text-anchor="middle" font-size="9">拉力 ∝ 1 − p_ii</text>`);
  const pull = 'M 300 156 H 190';
  body.push(`<path class="dia-edge strong" d="${pull}" style="stroke:#a9bfa9"/>`);
  body.push(easePulse(pull, 0, 1.6));
  body.push(arrowHead(190, 156, -1, 0));
  body.push(cap(245, 146, '拉近', { size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));

  // 负样本（右，三个，推力权重不同）
  const negs = [[560, 70, 't_j 难负样本', 'p_ij 大 → 推力大', 1.0], [560, 140, 't_k 一般', 'p_ik 中', 0.55], [560, 210, 't_l 易负样本', 'p_il 小 → 推力小', 0.25]];
  negs.forEach(([x, y, name, sub, w], i) => {
    body.push(gradCard(UID, 'neg', x, y, 124, 48, '#cf9d92'));
    body.push(`<text class="dia-title" x="${x + 62}" y="${y + 20}" text-anchor="middle" font-size="10.5">${name}</text>`);
    body.push(`<text class="dia-sub" x="${x + 62}" y="${y + 37}" text-anchor="middle" font-size="8.5">${sub}</text>`);
    const d = `M 420 156 C 480 156, 500 ${y + 24}, ${x} ${y + 24}`;
    body.push(`<path class="dia-edge" d="${d}" style="stroke:var(--seal);stroke-opacity:${0.35 + w * 0.5}"/>`);
    body.push(easePulse(d, 0.3 + i * 0.3, 1.8));
    body.push(arrowHead(x, y + 24, 1, 0));
  });
  body.push(cap(480, 120, '推开（权重 = p_ij）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(sumBar(36, 268, 648, '式 (8)：∂L/∂v_i = (1/Bτ) Σ_{j≠i} p_ij (t_j − t_i)；p_ii → 1 时整行梯度归零', 26, 10));
  body.push(sealCallout(36, 302, 648, 'hard negative mining 不是额外模块：softmax 自动给最容易混淆的负样本最大排斥力，是归一化的导数属性', 26, 9.5));
  return scene(720, 342, body, { label: '对比梯度吸引排斥分解：anchor 被拉向正样本系数 1 减 p_ii，被推开负样本权重 p_ij，难负样本推力最大；p_ii 趋 1 梯度归零' }).svg();
}

/* ============================================================
 * 6.2 §3（afterHeading）— 温度 τ 锐度旋钮
 * ============================================================ */
function temperatureKnob() {
  const UID = 'tp';
  const body = [gradDefs(UID, [['cold', '#e9edf2', '#d9e1ea'], ['warm', '#f7edde', '#f0e1c8'], ['hot', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('温度 τ：锐度旋钮，两端失效，可学参数在中间找工作点'));

  // 轴
  body.push(`<line class="dia-edge strong" x1="60" y1="150" x2="660" y2="150"/>`);
  body.push(arrowHead(660, 150, 1, 0));
  body.push(cap(60, 172, 'τ → 0⁺（γ 大）', { mono: true, size: 9.5 }));
  body.push(cap(660, 172, 'τ → ∞（γ 小）', { mono: true, size: 9.5, anchor: 'end' }));
  // 三个区
  body.push(gradCard(UID, 'hot', 60, 70, 180, 56, '#cf9d92'));
  body.push(`<text class="dia-title" x="150" y="92" text-anchor="middle" font-size="11">概率全压最难负样本</text>`);
  body.push(`<text class="dia-sub" x="150" y="110" text-anchor="middle" font-size="9">梯度方差 + exp 数值压力爆炸</text>`);
  body.push(gradCard(UID, 'warm', 270, 70, 180, 56, '#cbb98d'));
  body.push(`<text class="dia-title" x="360" y="92" text-anchor="middle" font-size="11">工作点 init τ = 0.07</text>`);
  body.push(`<text class="dia-sub" x="360" y="110" text-anchor="middle" font-size="9">γ ≈ 14.3 · clamp γ ≤ 100</text>`);
  body.push(gradCard(UID, 'cold', 480, 70, 180, 56, '#9fb0c6'));
  body.push(`<text class="dia-title" x="570" y="92" text-anchor="middle" font-size="11">p_ij → 1/B 均匀</text>`);
  body.push(`<text class="dia-sub" x="570" y="110" text-anchor="middle" font-size="9">× 1/τ → 梯度趋 0，学不动</text>`);
  body.push(`<line class="dia-edge dash" x1="150" y1="126" x2="150" y2="150"/>`);
  body.push(`<line class="dia-edge dash" x1="360" y1="126" x2="360" y2="150"/>`);
  body.push(`<line class="dia-edge dash" x1="570" y1="126" x2="570" y2="150"/>`);

  // logit 幅度
  body.push(cap(36, 206, 'logit 幅度被钳在 ±γ：γ = 14.3 → ±14.3；γ = 100 → ±100（同样余弦差，锐度差 7 倍）', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 222, 648, '式 (10)：∂L_i/∂t = γ (Σ_j p_ij c_ij − c_ii)；正样本占优 → 调尖，落后 → 调软', 26, 10));
  body.push(sealCallout(36, 256, 648, '可学 t = log γ 是自动校准器；clamp 100 封顶数值（配合 log-sum-exp），温度是模型的一部分、不是推理采样旋钮', 26, 9.5));
  return scene(720, 296, body, { label: '温度 τ 锐度旋钮：τ 趋 0 概率压最难负样本梯度爆炸，τ 趋无穷均匀梯度归零，工作点 init 0.07 clamp γ 100；可学温度按正样本优势自校准' }).svg();
}

/* ============================================================
 * 6.2 §4（afterHeading）— batch Monte Carlo 误差
 * ============================================================ */
function batchMonteCarlo() {
  const UID = 'bt';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('batch size = 负样本池大小：分母是 B−1 样本的 Monte Carlo 估计'));

  body.push(cap(36, 62, 'Monte Carlo 相对误差 ∝ 1/√B（条长 ∝ 误差百分比）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 91, 'B = 256', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="80" width="360" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(528, 91, '≈ 6%', { mono: true, size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(150, 123, 'B = 32768', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="112" width="36" height="16" rx="3" fill="url(#${UID}-ok)" stroke="#a9bfa9"/>`);
  body.push(cap(204, 123, '≈ 0.6%（缩 √(32768/256) ≈ 11.3 倍；条按舍入 6% → 0.6%）', { mono: true, size: 9.5 }));

  body.push(gradCard(UID, 'panel', 36, 150, 648, 96, '#cbb98d'));
  body.push(cap(52, 174, '渐近分解（式 13，M → ∞）：L_row − log M → alignment 项 + uniformity 项', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(52, 200, '· B 大 → 第二项 Monte Carlo 估计更准 → uniformity 真正被优化，不被噪声稀释', { size: 9.5 }));
  body.push(cap(52, 220, '· 随机基线 log B 随 batch 对数增长：大 batch 是更难的分类题，需要更强对齐信号', { size: 9.5 }));
  body.push(cap(52, 240, '· 负样本池同时是 p_data 的采样近似：B 大覆盖文本流形更全', { size: 9.5 }));

  body.push(sealCallout(36, 262, 648, '有效 B 由全局 all-gather 后的 batch 决定，与单卡 micro-batch、梯度累积步数无关（open_clip 先 gather 再算 S）', 26, 9.5));
  return scene(720, 302, body, { label: 'batch Monte Carlo：B 256 误差约 6%，B 32768 约 0.6%，按 1 除根号 B 收缩；渐近分解为 alignment 加 uniformity，有效 B 由全局 gather 决定' }).svg();
}

/* ============================================================
 * 6.2 §5（afterHeading）— zero-shot 分类 = 检索
 * ============================================================ */
function zeroShotRetrieval() {
  const UID = 'zs';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['norm', '#ecf2ec', '#dfe9df'], ['attn', '#f8ebe6', '#f1d8cf']])];
  body.push(title('zero-shot 分类 = 以文搜图：类名套模板过文本塔，现场生成分类头'));

  // 文本库构建 lane
  body.push(statCard(UID, 'data', 36, 56, 130, 48, '#cbb98d', '类别集合', '{1, …, K}', '', ''));
  body.push(statCard(UID, 'op', 196, 56, 150, 48, '#aebcd2', 'prompt 模板', 'a photo of a {label}', '', ''));
  body.push(statCard(UID, 'op', 376, 56, 120, 48, '#aebcd2', '文本塔 g', '80 模板集成', '', ''));
  body.push(statCard(UID, 'norm', 526, 56, 158, 48, '#a9bfa9', 't_prompt(y)', '平均再单位化 · 可离线缓存', '', ''));
  body.push(edge([166, 80], [196, 80], { nodes: [], pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'z0' }));
  body.push(edge([346, 80], [376, 80], { nodes: [], pulse: true, dur: 1.6, delay: 0.2, uid: UID, eid: 'z1' }));
  body.push(edge([496, 80], [526, 80], { nodes: [], pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 'z2' }));

  // 图像查询 lane
  body.push(statCard(UID, 'data', 36, 140, 130, 48, '#cbb98d', '图像 x', '视觉塔 → v_x', '', ''));
  body.push(statCard(UID, 'attn', 376, 140, 308, 48, '#cf9d92', 'p(y|x) = softmax(⟨v_x, t_prompt⟩/τ)', 'argmax 即预测类别（式 14）', '', ''));
  body.push(edge([166, 164], [376, 164], { nodes: [], pulse: true, dur: 2.0, delay: 0.6, uid: UID, eid: 'z3' }));
  body.push(edge([605, 104], [605, 140], { nodes: [], pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 'z4' }));

  body.push(cap(36, 216, '「零」= 零次梯度更新：分类头由文本塔现场生成，权重一个不动。增删类别 = 增删几条编码好的文本，不碰权重 → 开放词表', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 236, '推理期分类 = 一次矩阵乘 [n, d] × [d, K]；τ 直接复用训练收敛值（检索分辨率与训练锐度是同一个量）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 252, 648, 'prompt ensembling：80 模板 embedding 平均再单位化，消掉措辞方差、留下类别语义主方向；把查询拉回 caption 语域', 26, 9.5));
  return scene(720, 292, body, { label: 'zero-shot 检索：类名套 80 模板过文本塔单位化成可检索库，图像 embedding 与库算余弦除温度 softmax 取 argmax；零次梯度更新，开放词表' }).svg();
}

/* ============================================================
 * 6.2 §6（afterHeading）— alignment / uniformity 几何诊断
 * ============================================================ */
function geometryDiagnostics() {
  const UID = 'gd';
  const body = [gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('两个几何诊断：alignment 管对得齐，uniformity 管铺得开'));

  // 三个球面示意
  const sphere = (cx, cy, r, mode) => {
    let s = `<circle cx="${cx}" cy="${cy}" r="${r}" fill="none" stroke="var(--rule)" stroke-width="1.1"/>`;
    if (mode === 'ok') {
      for (let k = 0; k < 10; k++) { const a = k / 10 * 2 * Math.PI; s += `<circle cx="${(cx + r * 0.72 * Math.cos(a)).toFixed(1)}" cy="${(cy + r * 0.72 * Math.sin(a)).toFixed(1)}" r="2.6" fill="#a9bfa9"/>`; }
      s += `<circle cx="${cx - 8}" cy="${cy - 6}" r="3" fill="var(--seal)"/><circle cx="${cx + 2}" cy="${cy - 2}" r="3" fill="var(--seal)"/>`;
    } else if (mode === 'collapse') {
      for (let k = 0; k < 10; k++) { const a = -0.5 + k * 0.06; s += `<circle cx="${(cx + r * 0.7 * Math.cos(a)).toFixed(1)}" cy="${(cy + r * 0.7 * Math.sin(a)).toFixed(1)}" r="2.6" fill="var(--seal)"/>`; }
    } else {
      for (let k = 0; k < 8; k++) { const a = k / 8 * 2 * Math.PI; s += `<circle cx="${(cx + r * 0.72 * Math.cos(a)).toFixed(1)}" cy="${(cy + r * 0.72 * Math.sin(a)).toFixed(1)}" r="2.6" fill="#a9bfa9"/>`; }
      s += `<circle cx="${cx - 16}" cy="${cy - 10}" r="3" fill="var(--seal)"/><circle cx="${cx + 16}" cy="${cy + 12}" r="3" fill="var(--seal)"/>`;
    }
    return s;
  };
  const panels = [[36, 'ok', '健康', '正样本贴合 + 点铺开'], [264, 'collapse', '塌缩', 'uniformity 高：挤成细锥'], [492, 'mismatch', '错配', 'alignment 高：正样本 cos 低']];
  panels.forEach(([x, mode, name, sub]) => {
    body.push(gradCard(UID, mode === 'ok' ? 'ok' : 'bad', x, 52, 192, 150, mode === 'ok' ? '#a9bfa9' : '#cf9d92'));
    body.push(cap(x + 96, 74, name, { size: 11, anchor: 'middle', weight: '650', color: mode === 'ok' ? 'var(--ink)' : 'var(--seal-deep)' }));
    body.push(sphere(x + 96, 130, 38, mode));
    body.push(cap(x + 96, 190, sub, { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  body.push(sumBar(36, 218, 320, '式 (16)：L_align = 2 − 2 E[cosθ]', 26, 10));
  body.push(sumBar(368, 218, 316, '式 (17)：L_uniform = log E[exp(−2‖v−v′‖²)]', 26, 9.5));
  body.push(sealCallout(36, 256, 648, '「loss 在降但检索不行」拆到具体一项：alignment 高 = 图文错配，uniformity 高 = 表征塌缩；两指标都在留出集上测', 26, 9.5));
  return scene(720, 296, body, { label: '几何诊断：健康球面正样本贴合且点铺开，塌缩挤成细锥 uniformity 高，错配正样本夹角大 alignment 高；两指标对应两种失败模式' }).svg();
}

/* ============================================================
 * 6.3 §2 末（block 0）— VAE 数据流
 * ============================================================ */
function vaeFlow() {
  const UID = 'ae';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['proj', '#f5efe2', '#ece1cb'], ['attn', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('VAE 数据流：编码器出高斯参数，重参数化采样 z，解码器重建；loss = 重建 + β·KL'));

  body.push(zone({ x: 24, y: 48, w: 360, h: 270, label: 'encode：摊销后验 q_φ(z|x)（§2.1）' }));
  const cards = [
    ['data', 78, 'x [B, H, W, C]', ''],
    ['op', 134, '编码器 E_φ', 'conv 下采样'],
    ['proj', 190, 'μ_φ(x), σ_φ(x)', '高斯参数 [B, h, w, c]'],
    ['data', 248, 'z = μ_φ + σ_φ ⊙ ε', '式 (9) · 采样在梯度图内'],
  ];
  const pts = cards.map(([g, y, t, s]) => {
    body.push(gradCard(UID, g, 120, y, 240, 42, g === 'op' ? '#aebcd2' : '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="240" y="${y + (s ? 18 : 26)}" text-anchor="middle" font-size="11.5">${t}</text>`);
    if (s) body.push(`<text class="dia-sub" x="240" y="${y + 34}" text-anchor="middle" font-size="8.5">${s}</text>`);
    return [240, y, y + 42];
  });
  body.push(gradCard(UID, 'proj', 30, 252, 80, 34, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="70" y="274" text-anchor="middle" font-size="10">ε ~ N(0,I)</text>`);
  for (let i = 0; i < 3; i++) {
    const d = `M 240 ${pts[i][2]} V ${pts[i + 1][1]}`;
    body.push(`<path class="dia-edge strong" d="${d}"/>`); body.push(easePulse(d, i * 0.35, 1.6)); body.push(arrowHead(240, pts[i + 1][1], 0, 1));
  }
  body.push(edge([110, 269], [120, 269], { nodes: [], pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 'ep' }));

  body.push(zone({ x: 24, y: 336, w: 360, h: 140, label: 'decode：重建 x̂ = D_θ(z)' }));
  body.push(gradCard(UID, 'op', 120, 372, 240, 40, '#aebcd2'));
  body.push(`<text class="dia-title" x="240" y="389" text-anchor="middle" font-size="12">解码器 D_θ</text>`);
  body.push(`<text class="dia-sub" x="240" y="404" text-anchor="middle" font-size="8.5">conv 上采样</text>`);
  body.push(gradCard(UID, 'data', 120, 428, 240, 40, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="240" y="453" text-anchor="middle" font-size="12">x̂ [B, H, W, C]</text>`);
  const dz = 'M 240 290 V 372'; body.push(`<path class="dia-edge strong" d="${dz}"/>`); body.push(easePulse(dz, 1.05, 1.8)); body.push(arrowHead(240, 372, 0, 1));
  const dx = 'M 240 412 V 428'; body.push(`<path class="dia-edge strong" d="${dx}"/>`); body.push(easePulse(dx, 1.4, 1.6)); body.push(arrowHead(240, 428, 0, 1));

  // loss
  body.push(gradCard(UID, 'attn', 430, 420, 264, 52, '#cf9d92'));
  body.push(`<text class="dia-title dia-mono" x="562" y="442" text-anchor="middle" font-size="11.5">L = −log p_θ(x|z) + β·KL</text>`);
  body.push(`<text class="dia-sub" x="562" y="460" text-anchor="middle" font-size="9">式 (8)：重建 + 先验匹配</text>`);
  body.push(edge([360, 448], [430, 446], { nodes: [], pulse: true, dur: 1.8, delay: 1.7, uid: UID, eid: 'rl' }));
  const kl = 'M 360 211 H 616 V 420';
  body.push(`<path class="dia-edge dash" d="${kl}"/>`); body.push(easePulse(kl, 1.9, 2.2));
  body.push(cap(488, 202, 'β·KL(q_φ ‖ N(0,I))（式 7 闭式，无采样）', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(400, 100, 'q_φ(z|x) = N(μ_φ, diag σ_φ²)', { mono: true, size: 9.5 }));
  body.push(cap(400, 155, '摊销：一张网络服务所有 x', { size: 9.5 }));
  body.push(cap(400, 270, '梯度经 μ,σ 直通（式 10）', { size: 9.5 }));
  body.push(cap(400, 392, '[B,h,w,c] → [B,H,W,C]', { mono: true, size: 9.5 }));
  return scene(720, 492, body, { label: 'VAE 数据流：编码器出高斯参数，重参数化采样 z 在梯度图内，解码器重建；loss 为重建项加 β 乘 KL 闭式项' }).svg();
}

/* ============================================================
 * 6.3 §3.2（block 1）— VQ 前向硬量化 / 反向 STE
 * ============================================================ */
function vqStraightThrough() {
  const UID = 'vq';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['cache', '#f5efe2', '#ece1cb'], ['attn', '#f8ebe6', '#f1d8cf'], ['plain', '#f3f1ea', '#e9e5da']])];
  body.push(title('VQ：前向硬量化查表，反向把 argmin 当恒等映射、梯度原样拷贝（式 11–13）'));

  // codebook
  body.push(zone({ x: 150, y: 48, w: 300, h: 70, label: 'codebook E_cb：K 个 entry' }));
  for (let k = 0; k < 6; k++) {
    const hot = k === 2;
    body.push(`<rect class="${hot ? 'dia-mx-hot' : ''}" x="${170 + k * 40}" y="80" width="30" height="24" rx="4" ${hot ? '' : 'fill="var(--paper-raised)" stroke="var(--rule)"'}/>`);
    body.push(`<text class="dia-mono" x="${185 + k * 40}" y="96" font-size="9.5" text-anchor="middle" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-faint)'}">e${['₁', '₂', '₃', '₄', '₅', '₆'][k]}</text>`);
  }
  body.push(cap(300, 134, 'k* = argmin_k ‖z_e(i,j) − e_k‖（式 11）', { mono: true, size: 9.5, anchor: 'middle' }));

  // 前向链
  body.push(cap(36, 162, '前向', { size: 10.5, color: 'var(--ink-soft)' }));
  const fwd = [['data', 36, 100, 'z_e', ''], ['op', 164, 120, 'argmin 查表', '最近邻 · 式 11'], ['cache', 312, 100, 'z_q', '= e_{k*}'], ['op', 440, 64, 'D', ''], ['data', 532, 90, 'x̂', ''], ['attn', 650, 60, 'L', '式 14']];
  const fp = fwd.map(([g, x, w, t, s]) => {
    body.push(gradCard(UID, g, x, 172, w, 46, g === 'attn' ? '#cf9d92' : g === 'op' ? '#aebcd2' : '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${172 + (s ? 19 : 27)}" text-anchor="middle" font-size="11.5">${t}</text>`);
    if (s) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${172 + 36}" text-anchor="middle" font-size="8">${s}</text>`);
    return [x, x + w, 195];
  });
  body.push(edge([300, 118], [224, 172], { nodes: [], dash: true, uid: UID, eid: 'lk' }));
  for (let i = 0; i < 5; i++) body.push(edge([fp[i][1], fp[i][2]], [fp[i + 1][0], fp[i + 1][2]], { nodes: [], pulse: true, dur: 1.8, delay: i * 0.28, uid: UID, eid: `f${i}` }));

  // 反向梯度链
  body.push(cap(36, 252, '反向', { size: 10.5, color: 'var(--ink-soft)' }));
  const bwd = [['plain', 536, 88, '∂L/∂x̂'], ['plain', 312, 88, '∂L/∂z_q'], ['plain', 36, 88, '∂L/∂z_e']];
  const bp = bwd.map(([g, x, w, t]) => {
    body.push(gradCard(UID, g, x, 262, w, 36, '#c6c0af'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="285" text-anchor="middle" font-size="10.5">${t}</text>`);
    return [x, x + w, 280];
  });
  body.push(edge([680, 218], [580, 262], { nodes: [], dash: true, pulse: true, dur: 1.6, delay: 1.3, uid: UID, eid: 'b0' }));
  body.push(edge([bp[0][0], bp[0][2]], [bp[1][1], bp[1][2]], { nodes: [], dash: true, pulse: true, dur: 1.8, delay: 1.5, uid: UID, eid: 'b2' }));
  const ste = 'M 312 280 C 280 330, 150 330, 124 280';
  body.push(`<path class="dia-edge dash" style="stroke:var(--seal-deep);stroke-opacity:0.55" d="${ste}"/>`);
  body.push(easePulse(ste, 1.9, 1.6));
  body.push(cap(218, 336, 'STE：原样拷贝（式 13）· 雅可比 = I', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge([bp[2][0] + 44, 262], [80, 218], { nodes: [], dash: true, pulse: true, dur: 1.6, delay: 2.2, uid: UID, eid: 'b3' }));

  body.push(sealCallout(36, 356, 648, '拷贝误差 ∝ ‖z_q − z_e‖；commitment 项 β‖z_e − sg[e]‖² 把 z_e 拉向所选 code，压住近似误差（式 14，β = 0.25）', 26, 9.5));
  return scene(720, 396, body, { label: 'VQ 前向硬量化与反向 STE：argmin 查表不可微，反向按恒等映射把梯度从 z_q 拷回 z_e，commitment 项压住拷贝误差' }).svg();
}

/* ============================================================
 * 6.3 §5（block 2）— RVQ 残差级联
 * ============================================================ */
function rvqCascade() {
  const UID = 'rq';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['cache', '#f5efe2', '#ece1cb'], ['attn', '#f8ebe6', '#f1d8cf']])];
  body.push(title('RVQ 残差级联：残差逐级过量化器，每级选出码汇入求和，末级残差即总误差'));

  body.push(zone({ x: 24, y: 52, w: 560, h: 104, label: '残差递推 r_{i+1} = r_i − e_i（式 20）· STE 逐级适用' }));
  body.push(gradCard(UID, 'data', 36, 84, 90, 52, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="81" y="106" text-anchor="middle" font-size="12.5">z_e</text>`);
  body.push(`<text class="dia-sub dia-mono" x="81" y="124" text-anchor="middle" font-size="8.5">h×w×d_e</text>`);
  const qs = [0, 1, 2].map((i) => {
    const x = 168 + i * 150;
    body.push(gradCard(UID, 'op', x, 84, 84, 52, '#aebcd2'));
    body.push(`<text class="dia-title dia-mono" x="${x + 42}" y="106" text-anchor="middle" font-size="12.5">Q${['₁', '₂', '₃'][i]}</text>`);
    body.push(`<text class="dia-sub" x="${x + 42}" y="124" text-anchor="middle" font-size="8.5">最近邻</text>`);
    return [x, x + 84, 110];
  });
  body.push(edge([126, 110], [168, 110], { nodes: [], pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 's0' }));
  body.push(edge([252, 110], [318, 110], { nodes: [], pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 's1' }));
  body.push(edge([402, 110], [468, 110], { nodes: [], pulse: true, dur: 1.6, delay: 0.8, uid: UID, eid: 's2' }));
  ['r₁', 'r₂', 'r₃'].forEach((t, i) => body.push(cap(147 + i * 150, 150, t, { mono: true, size: 10, anchor: 'middle' })));
  body.push(edge([552, 110], [576, 110], { nodes: [], dash: true, uid: UID, eid: 's3', arrow: false }));
  body.push(cap(592, 96, '··· 共 n_q 级', { mono: true, size: 9.5 }));

  // 每级 e_i 汇入求和轨
  const es = [0, 1, 2].map((i) => {
    const x = 176 + i * 150;
    body.push(gradCard(UID, 'cache', x, 184, 76, 38, '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + 38}" y="208" text-anchor="middle" font-size="11">e${['₁', '₂', '₃'][i]} ∈ C${['₁', '₂', '₃'][i]}</text>`);
    return [x + 38, 184, 222];
  });
  qs.forEach((q, i) => body.push(edge([q[0] + 42, 136], [es[i][0], 184], { nodes: [], pulse: true, dur: 1.5, delay: 0.35 + i * 0.4, uid: UID, eid: `t${i}`, arrow: false })));
  const rail = 'M 214 244 H 612';
  es.forEach((e) => body.push(`<line class="dia-edge" x1="${e[0]}" y1="222" x2="${e[0]}" y2="244"/>`));
  body.push(`<path class="dia-edge strong" d="${rail}"/>`); body.push(easePulse(rail, 1.5, 1.8, 3.6));
  body.push(gradCard(UID, 'op', 620, 224, 76, 40, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="658" y="249" text-anchor="middle" font-size="11">ẑ = Σ eᵢ</text>`);

  body.push(gradCard(UID, 'attn', 596, 168, 100, 34, '#cf9d92'));
  body.push(`<text class="dia-title dia-mono" x="646" y="190" text-anchor="middle" font-size="9.5">误差 ‖r_{n_q+1}‖</text>`);
  body.push(edge([576, 110], [646, 168], { nodes: [], dash: true, pulse: true, dur: 2.0, delay: 2.2, uid: UID, eid: 'er', arrow: false }));
  body.push(cap(646, 216, '= ‖z_e − ẑ‖', { mono: true, size: 9, anchor: 'middle' }));

  body.push(sumBar(36, 282, 648, '每位点 = n_q 个下标 (k₁..k_{n_q}) ∈ [K]^{n_q}；误差 = ‖r_{n_q+1}‖ = ‖z_e − ẑ‖', 26, 10));
  body.push(cap(36, 326, '级数越深、残差越集中、同 K 量化半径越小（经验性质，无严格单调保证）；只传前 m 级即低码率版', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 342, body, { label: 'RVQ 残差级联：残差沿脊柱逐级过量化器，每级选出码 e_i 汇入求和得 z hat，末级残差即总误差' }).svg();
}

/* ============================================================
 * 6.3 §1（afterHeading）— 压缩位点数对比
 * ============================================================ */
function compressionTiers() {
  const UID = 'cp';
  const body = [gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('为什么不在像素空间生成：512² 图 = 786432 个标量，压缩后位点数骤降'));

  body.push(sealCallout(36, 52, 648, '像素序列：512 × 512 × 3 = 786432 个标量 ≈ 26 万位（每像素 3 个 8-bit 值）——任何自回归模型都无法在这个长度上工作', 26, 9.5));

  body.push(cap(36, 104, '同一张 512² 图，不同压缩档留下的 latent 位点数（条长 ∝ 位点数）：', { size: 10, color: 'var(--ink-soft)' }));
  const tiers = [['硬切 patch p=8（固定算子）', 4096, 'warm'], ['f8（SD 系）· 64×64', 4096, 'warm'], ['f32（DC-AE）· 16×16', 256, 'cool'], ['f64（DC-AE）· 8×8', 64, 'cool']];
  tiers.forEach(([name, n, g], i) => {
    const y = 120 + i * 40;
    const bw = n / 4096 * 300;
    body.push(cap(36, y + 14, name, { size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="250" y="${y}" width="${bw}" height="18" rx="3" fill="url(#${UID}-${g})" stroke="${g === 'warm' ? '#cbb98d' : '#aebcd2'}"/>`);
    body.push(cap(250 + bw + 8, y + 14, `${n} 位点`, { mono: true, size: 9.5, weight: '650' }));
  });
  body.push(cap(36, 292, 'f64 的 64 位点已低于 ViT 224/16 的 196 这一量级；对照 26 万像素序列省约三个半量级', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 308, 648, '可学压缩 vs 硬切 patch：encoder 是被重建目标监督过的非线性压缩，丢什么、留什么由数据决定，不由网格决定', 26, 9.5));
  return scene(720, 348, body, { label: '压缩位点数：512 平方图 786432 标量，硬切 patch p8 与 f8 留 4096 位点，f32 留 256，f64 留 64；可学压缩由数据决定保留细节' }).svg();
}

/* ============================================================
 * 6.3 §2.6（afterHeading）— posterior collapse
 * ============================================================ */
function posteriorCollapse() {
  const UID = 'pc';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(title('posterior collapse：decoder 强到不看 z，KL 把后验拉成先验，latent 通道报废'));

  body.push(statCard(UID, 'data', 36, 60, 120, 48, '#cbb98d', 'x', '输入图像', '', ''));
  body.push(statCard(UID, 'op', 196, 60, 140, 48, '#aebcd2', 'encoder', 'q_φ(z|x)', '', ''));
  body.push(statCard(UID, 'op', 376, 60, 140, 48, '#aebcd2', 'decoder', 'p_θ(x|z)', '', ''));
  body.push(statCard(UID, 'data', 556, 60, 128, 48, '#cbb98d', 'x̂', '重建', '', ''));
  body.push(edge([156, 84], [196, 84], { nodes: [], pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'p0' }));
  body.push(edge([336, 84], [376, 84], { nodes: [], pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 'p1' }));
  body.push(edge([516, 84], [556, 84], { nodes: [], pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 'p2' }));
  // 旁路：自回归 decoder 用 x_<t 直接预测
  const bypass = 'M 96 108 C 96 150, 446 150, 446 108';
  body.push(`<path class="dia-edge dash" style="stroke:var(--seal);stroke-opacity:0.6" d="${bypass}"/>`);
  body.push(easePulse(bypass, 0.9, 2.0));
  body.push(cap(271, 166, '自回归旁路：x_<t 已足以预测 x_t，z 被绕过', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'bad', 36, 176, 320, 96, '#cf9d92'));
  body.push(cap(52, 198, '死锁链条', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 222, 'recon 对 z 不敏感 → KL 单独最优 q = p(z)', { size: 9.5 }));
  body.push(cap(52, 242, '→ KL → 0，z 不带 x 的任何信息', { size: 9.5 }));
  body.push(cap(52, 262, '信号：从 N(0,I) 采样与编码真实图不可区分', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 376, 176, 308, 96, '#a9bfa9'));
  body.push(cap(392, 198, '缓解（打破 recon 与 KL 失衡）', { size: 10.5, weight: '650' }));
  body.push(cap(392, 222, '· β 退火：前期 β=0 让 latent 先有用', { size: 9.5 }));
  body.push(cap(392, 242, '· free bits：每维 KL 免罚额度 λ', { size: 9.5 }));
  body.push(cap(392, 262, '· 限制 decoder 条件容量（砍自回归通路）', { size: 9.5 }));

  body.push(sealCallout(36, 288, 648, '图像 conv decoder（非自回归）collapse 压力天然较小；实践把 β 压到远小于 1，式 (8) 行为上接近确定性 AE', 26, 9.5));
  return scene(720, 328, body, { label: 'posterior collapse：自回归 decoder 绕过 z 使 recon 不敏感，KL 把后验拉成先验 latent 报废；缓解为 β 退火、free bits、弱 decoder' }).svg();
}

/* ============================================================
 * 6.3 §3.4（afterHeading）— codebook collapse 死锁
 * ============================================================ */
function codebookCollapse() {
  const UID = 'cc';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('codebook collapse：不选中 → 不更新 → 更不选中的正反馈死锁'));

  // 反馈环（4 节点）
  const loop = [[120, 70, 'entry 离数据流形偏远'], [420, 70, 'argmin 永不选它们'], [420, 150, 'n_i = 0 · sg 不给梯度流量'], [120, 150, '与数据距离不缩小']];
  loop.forEach(([x, y, t]) => {
    body.push(gradCard(UID, 'bad', x, y, 180, 44, '#cf9d92'));
    body.push(`<text class="dia-title" x="${x + 90}" y="${y + 27}" text-anchor="middle" font-size="10">${t}</text>`);
  });
  const segs = ['M 300 92 H 420', 'M 510 114 V 150', 'M 420 172 H 300', 'M 210 150 V 114'];
  segs.forEach((d, i) => { body.push(`<path class="dia-edge strong" style="stroke:var(--seal);stroke-opacity:0.6" d="${d}"/>`); body.push(easePulse(d, i * 0.4, 2.0)); });
  body.push(arrowHead(420, 92, 1, 0)); body.push(arrowHead(510, 150, 0, 1)); body.push(arrowHead(300, 172, -1, 0)); body.push(arrowHead(210, 114, 0, -1));
  body.push(cap(360, 134, '有效词表缩到远小于 K', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 诊断 + 缓解
  body.push(gradCard(UID, 'panel', 36, 220, 300, 92, '#cbb98d'));
  body.push(cap(52, 242, '诊断：使用分布 perplexity exp(H(u))', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(52, 268, '健康值应与 K 同量级', { size: 9.5 }));
  body.push(cap(52, 288, 'collapse 时掉到个位数', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'ok', 356, 220, 328, 92, '#a9bfa9'));
  body.push(cap(372, 242, '缓解（按作用层）', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(372, 266, '· EMA：code 更新与梯度噪声解耦', { size: 9.5 }));
  body.push(cap(372, 284, '· 死码重启：低使用率 entry 重置为 batch 内 z_e', { size: 9.5 }));
  body.push(cap(372, 302, '· 熵正则：目标函数强制均匀使用（LFQ，§6）', { size: 9.5 }));
  return scene(720, 328, body, { label: 'codebook collapse 正反馈死锁：entry 偏远不被选、不更新、更不被选；诊断用使用分布 perplexity，缓解为 EMA、死码重启、熵正则' }).svg();
}

/* ============================================================
 * 6.3 §4（afterHeading）— VQGAN 两项补丁 + 自适应 λ
 * ============================================================ */
function vqganPatches() {
  const UID = 'vg';
  const body = [gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['op', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('VQGAN 两项补丁：LPIPS 换特征空间监督，PatchGAN 逐块判真假'));

  body.push(gradCard(UID, 'bad', 36, 52, 320, 120, '#cf9d92'));
  body.push(cap(52, 76, '逐像素 MSE 的盲区', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 100, '真实解多峰（草地像素排列有无穷多种）', { size: 9.5 }));
  body.push(cap(52, 120, 'MSE 学到众解的均值 → 模糊', { size: 9.5 }));
  body.push(cap(52, 146, '「平均草地」在像素空间是合格答案', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'ok', 376, 52, 308, 120, '#a9bfa9'));
  body.push(cap(392, 76, '补丁一：LPIPS 感知损失（式 16）', { size: 11, weight: '650' }));
  body.push(cap(392, 100, '用 VGG 中间层特征代替像素算距离', { size: 9.5 }));
  body.push(cap(392, 120, '特征对「纹理相同、位置差几像素」不敏感', { size: 9.5 }));
  body.push(cap(392, 146, '监督从像素对齐换成语义对齐 → 模糊仍是错', { size: 9.5 }));

  body.push(gradCard(UID, 'op', 36, 188, 320, 110, '#aebcd2'));
  body.push(cap(52, 212, '补丁二：PatchGAN 对抗项（式 17/18）', { size: 11, weight: '650' }));
  body.push(cap(52, 236, '判别器输出 h×w 的 patch 级 logits', { size: 9.5 }));
  body.push(cap(52, 256, '每个位点只感受一个局部块，对全图取均值', { size: 9.5 }));
  body.push(cap(52, 280, 'hinge：真图推过 +1、假图压过 −1 后梯度归零', { size: 9.5 }));
  // patch logits 小网格
  for (let i = 0; i < 3; i++) for (let j = 0; j < 4; j++) body.push(`<rect x="${252 + j * 22}" y="${222 + i * 22}" width="19" height="19" rx="3" fill="#ecf0f6" stroke="#aebcd2" stroke-width="0.9"/>`);

  body.push(gradCard(UID, 'panel', 376, 188, 308, 110, '#cbb98d'));
  body.push(cap(392, 212, '自适应权重 λ（式 19）', { size: 11, weight: '650' }));
  body.push(cap(392, 238, 'λ = ‖∇_G_L L_rec‖ / (‖∇_G_L L_GAN‖ + δ)', { mono: true, size: 9.5 }));
  body.push(cap(392, 262, '按两边对 decoder 最后一层的梯度范数配比', { size: 9.5 }));
  body.push(cap(392, 282, '两项对输出端的拉力始终同阶（δ = 1e-6）', { size: 9.5 }));

  body.push(sealCallout(36, 314, 648, '常用档 f16、K = 1024：256² 图压成 16×16 = 256 个 code 网格，「图像 = 256 个离散 token」由此成为可用实现', 26, 9.5));
  return scene(720, 354, body, { label: 'VQGAN 两项补丁：LPIPS 用 VGG 特征换语义对齐避免模糊均值，PatchGAN 输出 patch 级 logits 加 hinge，自适应 λ 按梯度范数比让两项拉力同阶' }).svg();
}

/* ============================================================
 * 6.3 §6（afterHeading）— LFQ sign 量化 + 熵正则
 * ============================================================ */
function lfqEntropy() {
  const UID = 'lf';
  const body = [gradDefs(UID, [['data', '#f7edde', '#f0e1c8'], ['op', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('LFQ：取消查表，逐维取 sign；熵正则一压一抬防塌缩'));

  // sign 量化
  body.push(gradCard(UID, 'data', 36, 52, 320, 110, '#cbb98d'));
  body.push(cap(52, 76, 'lookup-free 量化（式 22）', { size: 11, weight: '650' }));
  body.push(cap(52, 100, 'q(z)_i = sign(z_i) ∈ {−1, +1}', { mono: true, size: 10.5 }));
  body.push(cap(52, 124, '隐式 codebook = 超立方体顶点集 {−1,+1}^d', { size: 9.5 }));
  body.push(cap(52, 144, '大小 2^d，token id = sign 模式的二进制编号', { size: 9.5 }));
  // 数轴 sign
  body.push(`<line class="dia-edge strong" x1="60" y1="176" x2="330" y2="176"/>`);
  body.push(`<circle cx="80" cy="176" r="4" fill="var(--seal)"/><circle cx="310" cy="176" r="4" fill="var(--seal)"/>`);
  body.push(cap(80, 192, '−1', { mono: true, size: 9, anchor: 'middle' })); body.push(cap(310, 192, '+1', { mono: true, size: 9, anchor: 'middle' }));

  // 熵正则一压一抬
  body.push(gradCard(UID, 'ok', 376, 52, 308, 110, '#a9bfa9'));
  body.push(cap(392, 76, '熵正则（式 23）：一压一抬', { size: 11, weight: '650' }));
  body.push(cap(392, 102, '↓ 逐样本熵 H(p_i(z)) 最小化', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(404, 120, '每维推向 0/1，贴向顶点，不许骑墙', { size: 9 }));
  body.push(cap(392, 142, '↑ batch 聚合熵 H(p̄_i) 最大化', { size: 9.5 }));
  body.push(cap(404, 160, '逐维边缘推向均匀，2^d 顶点被整批铺开', { size: 9 }));

  body.push(cap(36, 212, '没有最近邻检索（lookup-free 名字由此来）；STE 照旧 q^ST = z + sg[sign(z) − z]，梯度拷贝同式 (12)(13)', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 228, 648, '没有距离几何，「自然选中」不复存在——使用率必须由目标函数显式管理；这是 §3.4 collapse 的目标函数级解法', 26, 9.5));
  body.push(cap(36, 272, 'MAGVIT-v2 用 LFQ 把视频与图像量化进同一 vocabulary；主结果采样范式是 masked LM（掩码迭代解码），非严格逐 token 自回归', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 288, body, { label: 'LFQ 逐维 sign 量化隐式 codebook 2 的 d 次方顶点，熵正则逐样本熵压向顶点、batch 聚合熵抬向均匀，目标函数级防塌缩' }).svg();
}

/* ============================================================
 * 6.3 §7（afterHeading）— 现代连续 AE 三档
 * ============================================================ */
function modernAeTiers() {
  const UID = 'ma';
  const body = [gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#f5efe2', '#ece1cb'], ['c', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(title('现代连续 AE 三档：f8/4ch → f8/16ch → f32/f64（β 极小，接近确定性 AE）'));

  const tiers = [
    ['a', 52, '#cbb98d', 'SD-VAE（SD 1.x）', 'f8 · 4ch', 's = 0.18215 = 1/σ_z（σ_z ≈ 5.49）', '512² → 4096 位点'],
    ['b', 130, '#cbb98d', 'SD3 / FLUX', 'f8 · 16ch', 'FLUX：s = 0.3611、m = 0.1159（减均值+除方差）', '位点容量 ×4，序列长度不变'],
    ['c', 208, '#aebcd2', 'DC-AE（SANA 基石）', 'f32 / f64', '逐 block 非参捷径 + 三阶段高分辨率适配', '512² → 256 / 64 位点'],
  ];
  tiers.forEach(([g, y, stroke, name, f, mech, sites]) => {
    body.push(gradCard(UID, g, 36, y, 648, 64, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 24}" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 44}" font-size="10">${f}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 24}" text-anchor="end" font-size="10" fill="var(--ink-soft)">${mech}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 44}" text-anchor="end" font-size="9">${sites}</text>`);
  });

  body.push(sumBar(36, 286, 648, 'scaling factor 是分布标定不是结构：把 latent 归一到单位方差，匹配下游扩散 noise schedule', 26, 10));
  body.push(sealCallout(36, 320, 648, '坑：0.18215 不在 diffusers 版 config 里，出处是 CompVis/stable-diffusion 的 v1-inference.yaml；decode 侧先除以 s 再进 decoder', 26, 9.5));
  return scene(720, 360, body, { label: '现代 AE 三档：SD-VAE f8 4ch s 0.18215，SD3 FLUX f8 16ch 加 shift，DC-AE f32 f64 逐 block 捷径加三阶段适配；scaling factor 是单位方差标定' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { slug: '06-vision-representations/01-vit', replacesBlock: 0, title: 'ViT 数据流：patchify → encoder → 读出', svg: vitShapeFlow },
  { slug: '06-vision-representations/01-vit', afterHeading: /^## 2\. /, title: '读出口三条路线：CLS / GAP / attention pooling', svg: clsReadout },
  { slug: '06-vision-representations/01-vit', afterHeading: /^### 3\.3 /, title: 'RoPE-2D：轴向旋转与相对位移', svg: rope2dAxial },
  { slug: '06-vision-representations/01-vit', afterHeading: /^## 5\. /, title: 'Swin：window attention 与 shifted window', svg: swinWindows },
  { slug: '06-vision-representations/01-vit', afterHeading: /^## 6\. /, title: 'NaViT：packing 对照 padding', svg: navitPack },
  { slug: '06-vision-representations/01-vit', afterHeading: /^## 7\. /, title: 'SigLIP：逐对解耦对照 InfoNCE 行耦合', svg: siglipPairs },
  { slug: '06-vision-representations/02-clip-and-contrastive', replacesBlock: 0, title: 'CLIP 一次训练步：双塔汇合与双向 CE', svg: clipDualTower },
  { slug: '06-vision-representations/02-clip-and-contrastive', afterHeading: /^### 2\.3 /, title: '对比梯度：吸引与排斥分解', svg: contrastiveForces },
  { slug: '06-vision-representations/02-clip-and-contrastive', afterHeading: /^## 3\. /, title: '温度 τ：锐度旋钮与自校准', svg: temperatureKnob },
  { slug: '06-vision-representations/02-clip-and-contrastive', afterHeading: /^## 4\. /, title: 'batch size：Monte Carlo 误差', svg: batchMonteCarlo },
  { slug: '06-vision-representations/02-clip-and-contrastive', afterHeading: /^## 5\. /, title: 'zero-shot 分类 = 检索', svg: zeroShotRetrieval },
  { slug: '06-vision-representations/02-clip-and-contrastive', afterHeading: /^## 6\. /, title: '几何诊断：alignment 与 uniformity', svg: geometryDiagnostics },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', replacesBlock: 0, title: 'VAE 数据流：重参数化与两项 loss', svg: vaeFlow },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', replacesBlock: 1, title: 'VQ 前向硬量化 / 反向 STE 梯度拷贝', svg: vqStraightThrough },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', replacesBlock: 2, title: 'RVQ 残差级联：逐级细化与求和', svg: rvqCascade },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^## 1\. /, title: '压缩位点数：像素 vs latent 各档', svg: compressionTiers },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^### 2\.6 /, title: 'posterior collapse：KL 项的暗面', svg: posteriorCollapse },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^### 3\.4 /, title: 'codebook collapse：死锁与缓解', svg: codebookCollapse },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^## 4\. /, title: 'VQGAN：感知损失与对抗项', svg: vqganPatches },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^## 6\. /, title: 'LFQ：sign 量化与熵正则', svg: lfqEntropy },
  { slug: '06-vision-representations/03-autoencoders-and-tokenizers', afterHeading: /^## 7\. /, title: '现代连续 AE 三档', svg: modernAeTiers },
];
