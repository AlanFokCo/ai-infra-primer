// Part 4（04-modern-architectures）场景图：替换各章无语言围栏 ASCII 块 + 主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow 软阴影、
// 左名/右值双栏、暖→冷 ramp、朱砂 seal-wash callout、easePulse 缓动脉冲、sig-bar 生长条、三层字级）。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s、sig-cell --i ≤ 2.8（fig-check 3.5s 截图时刻语义完整）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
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

// 朱砂 callout 条（代价 / 陷阱 / 注意）
const sealCallout = (x, y, w, text, h = 26, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });

// 纸面汇总条（公式 / 合计）
const sumBar = (x, y, w, text, h = 26, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { mono: true, size, weight: '650' });

// 左名 / 右值双栏卡（扫读）
const statCard = (UID, g, x, y, w, h, stroke, name, sub, metric, msub, hot = false) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 14}" y="${y + 22}" font-size="13">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub" x="${x + 14}" y="${y + 40}" font-size="9.5">${sub}</text>`);
  if (metric) out.push(`<text class="dia-mono" x="${x + w - 14}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`);
  if (msub) out.push(`<text class="dia-sub dia-mono" x="${x + w - 14}" y="${y + 40}" text-anchor="end" font-size="9">${msub}</text>`);
  return out.join('');
};

// 比例条行：label（左）+ 生长条（∝ value/max）+ 值（右）
const pbar = (UID, { x, y, label, value, max, w, tone = '#c9c4b8', delay = 0, suffix = '', hot = false, labelW = 120, grad = null }) => {
  const bw = Math.max(2, (value / max) * w);
  const fill = grad ? `url(#${UID}-${grad})` : tone;
  return cap(x, y + 11, label, { mono: true, size: 9.5, anchor: 'start', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }) +
    `<rect class="sig-bar" style="--i:${delay.toFixed(2)}" x="${x + labelW}" y="${y}" width="${bw.toFixed(1)}" height="14" rx="3" fill="${fill}"/>` +
    cap(x + labelW + bw + 8, y + 11, `${value}${suffix}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' });
};

// 小芯片（token / 头 / 块）
const chip = (x, y, w, h, text, { fill = '#f3f1ea', stroke = '#c6c0af', color = 'var(--ink)', size = 10.5, mono = true, cls = '', style = '', rx = 7 } = {}) =>
  `<rect class="${cls}" style="${style}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
  `<text class="${mono ? 'dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + size * 0.36}" text-anchor="middle" font-size="${size}" fill="${color}">${text}</text>`;

const SUBS = ['₁', '₂', '₃', '₄', '₅', '₆'];

/* ============================================================
 * 4.1 §3（block 0）— MHA / GQA / MQA：谁和谁共享一对 K/V
 * H_q = 32；GQA g = 4 ⇒ H_kv = 8；MQA 全局独一份。
 * 每 token 全层 cache（8B 形态，bf16）：512 / 128 / 16 KiB；满窗 131072：64 / 16 / 2 GiB。
 * ============================================================ */
function mhaGqaMqa() {
  const UID = 'p4mha';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['q', '#f3f1ea', '#e9e5da'], ['kv', '#f5efe2', '#ece1cb'], ['one', '#f8ebe6', '#f1d8cf'], ['bar', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, '谁和谁共享一对 K/V（H_q = 32）——省的是 cache 与带宽，打分 FLOPs 照付', { size: 12, color: 'var(--ink-soft)' }));

  const panels = [
    { x: 36, name: 'MHA（g = 1）', sub: '每头独占一对 K/V', kv: 'H_kv = 32', kib: 512, gib: 64, note: '反事实对照' },
    { x: 256, name: 'GQA（g = 4）', sub: '组内 4 头共享一对', kv: 'H_kv = 8', kib: 128, gib: 16, note: 'Llama-3.1 停在这' },
    { x: 476, name: 'MQA（g = 32）', sub: '全 32 头共享一对', kv: 'H_kv = 1', kib: 16, gib: 2, note: '质量可见下降' },
  ];
  panels.forEach((p, zi) => {
    body.push(gradCard(UID, 'panel', p.x, 46, 208, 214, zi === 2 ? '#cf9d92' : '#cbb98d'));
    body.push(`<text class="dia-title" x="${p.x + 14}" y="68" font-size="12.5">${p.name}</text>`);
    body.push(`<text class="dia-mono" x="${p.x + 194}" y="68" text-anchor="end" font-size="10.5" fill="var(--ink-soft)">${p.kv}</text>`);
    body.push(cap(p.x + 14, 86, p.sub, { size: 9.5 }));
    // Q 头行（画前 4 个，其余用省略号说明）
    for (let k = 0; k < 4; k++) {
      const qx = p.x + 14 + k * 46;
      const label = zi === 2 && k === 3 ? '…' : `h${SUBS[k]}`;
      body.push(chip(qx, 96, 36, 26, label, { fill: 'url(#' + UID + '-q)', stroke: '#c6c0af', size: 11 }));
      const qBot = [qx + 18, 122];
      if (zi === 0) {
        body.push(chip(qx, 156, 36, 26, `k${SUBS[k]}v${SUBS[k]}`, { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 8.5 }));
        body.push(edge(qBot, [qx + 18, 156], { pulse: true, dur: 1.6, delay: k * 0.22, uid: UID, eid: `m${k}` }));
      } else {
        const target = zi === 1 ? [p.x + 104, 156] : [p.x + 104, 156];
        body.push(edge(qBot, target, { pulse: true, dur: 1.6, delay: 0.2 + k * 0.22, uid: UID, eid: `z${zi}f${k}` }));
      }
    }
    if (zi === 0) body.push(cap(p.x + 14, 200, '32 头各一对（画前 4）', { size: 9 }));
    if (zi === 1) {
      body.push(chip(p.x + 76, 156, 56, 30, 'k₁v₁', { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 10.5 }));
      body.push(cap(p.x + 140, 175, '…共 8 组', { size: 9.5 }));
      body.push(cap(p.x + 14, 200, '每组 4 个 Q 头读同一对', { size: 9 }));
    }
    if (zi === 2) {
      body.push(chip(p.x + 66, 156, 76, 30, 'k, v', { fill: 'url(#' + UID + '-one)', stroke: '#cf9d92', size: 11 }));
      body.push(cap(p.x + 14, 200, '独一份，全头共用', { size: 9, color: 'var(--seal-deep)' }));
    }
    body.push(`<text class="dia-mono" x="${p.x + 14}" y="228" font-size="12" font-weight="650" fill="${zi === 2 ? 'var(--seal-deep)' : 'var(--ink)'}">${p.kib} KiB / token</text>`);
    body.push(cap(p.x + 14, 246, `满窗 131072：${p.gib} GiB · ${p.note}`, { size: 9 }));
  });

  body.push(cap(36, 288, '每 token 全层 cache（8B 形态，bf16）——条长 ∝ KiB（512 : 128 : 16）', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 298, label: 'MHA 反事实', value: 512, max: 512, w: 250, grad: 'bar', labelW: 110, suffix: ' KiB' }));
  body.push(pbar(UID, { x: 36, y: 322, label: 'GQA-8', value: 128, max: 512, w: 250, grad: 'bar', delay: 0.2, labelW: 110, suffix: ' KiB' }));
  body.push(pbar(UID, { x: 36, y: 346, label: 'MQA', value: 16, max: 512, w: 250, grad: 'seal', delay: 0.4, labelW: 110, suffix: ' KiB', hot: true }));
  body.push(cap(480, 309, 'GQA 把 32 份 K/V 收成 8 份：', { size: 9.5 }));
  body.push(cap(480, 325, 'K 侧行空间从 1 份回到 8 份，', { size: 9.5 }));
  body.push(cap(480, 341, '检索分辨率只比 MHA 少 4 倍', { size: 9.5 }));
  body.push(cap(480, 357, '（MQA 是少 32 倍）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 376, 648, 'MQA 的代价：32 个头共用同一片 K 侧玻璃、value 只剩一条通道——检索与输出分辨率同时塌缩到一份', 26, 9.5));
  body.push(cap(36, 420, '组内广播只是视图扩展（[B, 8, t, 128] 扩视到 [B, 32, t, 128]），不产生新字节；Q/O 参数与打分 FLOPs 一分不省', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 436, body, { label: 'MHA、GQA、MQA 三种共享方式：Q 头与 K/V 的对应关系，每 token 全层 cache 512、128、16 KiB 按比例条对照，MQA 的分辨率塌缩代价' }).svg();
}

/* ============================================================
 * 4.1 §4.2（block 1）— MLA 数据流：cache 只存 c^KV 与 k^R
 * u_t[7168] → W^DQ → c^Q[1536] → q^C[128] / q^R[64]；
 * W^DKV → c^KV[512]（cache 1）；W^KR → R_t → k^R[64]（cache 2，全头共享）；
 * score = (⟨q^C,k^C⟩ + ⟨q^R,k^R⟩)/√192 → softmax → o。
 * ============================================================ */
function mlaFlow() {
  const UID = 'p4mla';
  const body = [gradDefs(UID, [['in', '#f3f1ea', '#e9e5da'], ['proj', '#ecf0f6', '#dfe6ef'], ['q', '#f3f1ea', '#e9e5da'], ['kv', '#f5efe2', '#ece1cb'], ['rope', '#f8ebe6', '#f1d8cf'], ['attn', '#f9eeea', '#f1d8cf']])];
  body.push(cap(36, 28, 'MLA 数据流（DeepSeek-V3 维度）：内容走低秩压缩、位置走单独小通道，cache 只存两份', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 12) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 9));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub dia-mono" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('in', 36, 176, 110, 58, '#c6c0af', 'u_t', 'd = 7168');
  body.push(cap(36, 168, 'RMSNorm 后的 stream', { size: 9.5 }));
  card('proj', 212, 52, 132, 48, '#aebcd2', 'c_t^Q', '1536 · W^DQ');
  card('q', 410, 28, 142, 40, '#c6c0af', 'q^C_{t,h}', '128 · W_h^UQ', 11.5);
  card('rope', 410, 80, 142, 40, '#cf9d92', 'q^R_{t,h}', '64 · 经 R_t 旋转', 11.5);
  card('kv', 212, 176, 132, 52, '#cbb98d', 'c_t^KV', '512 · W^DKV');
  card('rope', 212, 258, 142, 48, '#cf9d92', 'k_t^R', '64 · 全头共享');
  card('attn', 566, 158, 138, 74, '#cf9d92', 'score → softmax', '/ √192 · 式 (9)', 11.5);
  card('in', 586, 268, 98, 46, '#c6c0af', 'o_t', '式 (10)');

  // cache 分区（只圈两份缓存项）
  body.push(zone({ x: 198, y: 164, w: 170, h: 154, tone: 'seal' }));
  body.push(cap(198, 334, 'cache 只存这两份：512 + 64 = 576 元素 / token / 层（bf16 = 1152 字节）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(edge([146, 190], [212, 76], { pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(edge([146, 202], [212, 202], { pulse: true, dur: 2.0, delay: 0.15, uid: UID, eid: 'b' }));
  body.push(edge([120, 234], [212, 282], { pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 'c' }));
  body.push(edge([344, 66], [410, 48], { pulse: true, dur: 1.8, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(edge([344, 86], [410, 100], { pulse: true, dur: 1.8, delay: 0.5, uid: UID, eid: 'e' }));
  body.push(edge([344, 202], [566, 186], { pulse: true, dur: 2.2, delay: 0.7, uid: UID, eid: 'f' }));
  body.push(`<path class="dia-edge" d="M 354 292 C 430 322, 540 306, 600 232"/>`);
  body.push(easePulse('M 354 292 C 430 322, 540 306, 600 232', 0.8, 2.2));
  body.push(arrowHead(600, 232, 0, -1));
  body.push(edge([552, 48], [600, 158], { pulse: true, dur: 2.2, delay: 0.6, uid: UID, eid: 'h' }));
  body.push(edge([552, 100], [620, 158], { pulse: true, dur: 2.2, delay: 0.65, uid: UID, eid: 'i' }));
  body.push(edge([635, 232], [635, 268], { pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 'j' }));
  body.push(arrowHead(635, 268, 0, 1));

  body.push(cap(150, 120, 'W^DQ', { mono: true, size: 9.5 }));
  body.push(cap(152, 196, 'W^DKV', { mono: true, size: 9.5 }));
  body.push(cap(126, 268, 'W^KR → R_t', { mono: true, size: 9.5 }));
  body.push(cap(410, 140, 'query 支路：每步现算、不缓存', { size: 9.5 }));
  body.push(cap(380, 250, 'W_h^UK / W_h^UV 挂在 latent 上：', { size: 9.5 }));
  body.push(cap(380, 266, '训练展开 · decode 吸收（§4.3–4.4）', { size: 9.5 }));

  body.push(sumBar(36, 356, 648, 'score =（⟨q^C, k^C⟩ + ⟨q^R, k^R⟩）/ √192：128 维内容项位置盲 + 64 维位置项只含 t − s', 26, 10));
  body.push(cap(36, 400, 'decoupled 的分工：k^C 全程不旋转（所以能压缩缓存）、k^R 全程不压缩（所以能逐位置旋转）——§4.1 的冲突被拆开绕开', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 418, '对照 MHA-32 反事实的 8192 元素：576 是 14.2 倍削减；V3 满窗 163840 单序列 10.7 GiB（反事实 610 GiB）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 434, body, { label: 'MLA 数据流：u_t 分三路，query 支路现算不缓存，KV 支路存 512 维 latent 与 64 维旋转 key 共 576 元素，score 分内容项与位置项' }).svg();
}

/* ============================================================
 * 4.1 §5.3（block 2）— FlashAttention tiling：scores 永不落 HBM
 * 外循环 j 载 K_j,V_j 驻留 SRAM；内循环 i 载 Q_i，S_ij 片上算，
 * 按式 (15)(16) 更新 (m_i,l_i,O_i)，内循环末 O_i ← O_i/l_i 写回（每块一次）。
 * ============================================================ */
function flashTiling() {
  const UID = 'p4fa';
  const body = [gradDefs(UID, [['hbm', '#eef1f4', '#e2e7ec'], ['sram', '#fbf7ef', '#f4ecdd'], ['q', '#f3f1ea', '#e9e5da'], ['kv', '#f5efe2', '#ece1cb'], ['s', '#f9eeea', '#f1d8cf'], ['acc', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'FlashAttention：Q/K/V 切块进片上 SRAM，scores 从生到死不落 HBM——输出与标准 attention 逐点相同', { size: 12, color: 'var(--ink-soft)' }));

  // 两个存储区（容量/带宽落差就地标注）
  body.push(gradCard(UID, 'hbm', 36, 46, 200, 268, '#aebcd2'));
  body.push(cap(50, 68, 'HBM（40–80 GB）', { size: 11, weight: '650' }));
  body.push(cap(50, 84, '带宽 1.5–2.0 TB/s', { mono: true, size: 9 }));
  body.push(gradCard(UID, 'sram', 276, 46, 408, 268, '#cbb98d'));
  body.push(cap(292, 68, '片上 SRAM（每 SM 192 KB）', { size: 11, weight: '650' }));
  body.push(cap(292, 84, '聚合带宽约 19 TB/s —— 容量差约五个数量级', { mono: true, size: 9 }));

  // HBM 侧：Q 行块 / K,V 列块 / O 写回
  body.push(cap(50, 108, 'Q 行块', { mono: true, size: 9.5 }));
  for (let i = 0; i < 4; i++) body.push(chip(50, 116 + i * 30, 50, 24, `Q${SUBS[i]}`, { fill: 'url(#' + UID + '-q)', stroke: '#c6c0af', size: 10.5 }));
  body.push(cap(118, 108, 'K,V 列块', { mono: true, size: 9.5 }));
  for (let j = 0; j < 3; j++) {
    body.push(chip(118, 116 + j * 38, 42, 24, `K${SUBS[j]}`, { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 10 }));
    body.push(chip(166, 116 + j * 38, 42, 24, `V${SUBS[j]}`, { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 10 }));
  }
  body.push(chip(50, 252, 88, 28, 'O_i 写回', { fill: 'url(#' + UID + '-q)', stroke: '#c6c0af', size: 10 }));
  body.push(cap(50, 296, '内循环末 O_i ← O_i/l_i，每块仅此一次', { size: 9 }));

  // SRAM 侧：驻留 K_j/V_j + 流入 Q_i + 片上 S_ij + 累加器
  body.push(chip(292, 104, 76, 30, 'K_j', { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 11.5 }));
  body.push(chip(292, 142, 76, 30, 'V_j', { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 11.5 }));
  body.push(cap(292, 190, '外循环驻留本轮', { size: 9 }));
  body.push(chip(400, 104, 104, 38, 'Q_i', { fill: 'url(#' + UID + '-q)', stroke: '#c6c0af', size: 12 }));
  body.push(cap(510, 158, '内循环逐块流入', { size: 9 }));
  body.push(gradCard(UID, 's', 400, 176, 150, 46, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="475" y="196" text-anchor="middle" font-size="11.5">S_ij = Q_i K_jᵀ</text>`);
  body.push(`<text class="dia-sub" x="475" y="212" text-anchor="middle" font-size="9">片上算，不写 HBM</text>`);
  body.push(gradCard(UID, 'acc', 380, 244, 200, 50, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="480" y="264" text-anchor="middle" font-size="11.5">(m_i, l_i, O_i)</text>`);
  body.push(`<text class="dia-sub" x="480" y="282" text-anchor="middle" font-size="9">按式 (15)(16) 换基准重缩放</text>`);
  body.push(cap(596, 196, 'S, P 从生到死', { size: 9.5 }));
  body.push(cap(596, 212, '都在 SRAM', { size: 9.5 }));

  // 装载通道：① K/V 低 lane、② Q 顶 lane（分道避让）
  const kLoad = 'M 160 128 C 210 128, 240 118, 292 118';
  const vLoad = 'M 208 166 C 240 166, 250 156, 292 156';
  const qLoad = 'M 100 128 C 180 88, 300 88, 400 112';
  body.push(`<path class="dia-edge" d="${kLoad}"/>`);
  body.push(`<path class="dia-edge" d="${vLoad}"/>`);
  body.push(`<path class="dia-edge" d="${qLoad}"/>`);
  body.push(easePulse(kLoad, 0.2, 2.2));
  body.push(easePulse(vLoad, 0.35, 2.2));
  body.push(easePulse(qLoad, 0, 2.4));
  body.push(arrowHead(292, 118, 1, 0));
  body.push(arrowHead(292, 156, 1, 0));
  body.push(arrowHead(400, 116, 1, 0));
  body.push(cap(240, 110, '①', { mono: true, size: 12, color: 'var(--seal)' }));
  body.push(cap(240, 88, '②', { mono: true, size: 12, color: 'var(--seal)' }));
  body.push(edge([368, 119], [440, 176], { pulse: true, dur: 1.6, delay: 0.7, uid: UID, eid: 'ks' }));
  body.push(edge([452, 142], [470, 176], { pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 'qs' }));
  const vPath = 'M 368 157 C 400 190, 400 220, 430 244';
  body.push(`<path class="dia-edge" d="${vPath}"/>`);
  body.push(easePulse(vPath, 0.85, 2.0));
  body.push(edge([475, 222], [475, 244], { pulse: true, dur: 1.4, delay: 1.05, uid: UID, eid: 'sa' }));
  const wb = 'M 380 269 C 300 269, 220 266, 138 266';
  body.push(`<path class="dia-edge strong" d="${wb}"/>`);
  body.push(easePulse(wb, 1.3, 2.2));
  body.push(arrowHead(138, 266, -1, 0));

  body.push(cap(36, 336, '① 外循环 j = 1..T/B_c：K_j, V_j 载入 SRAM 驻留本轮；② 内循环 i = 1..T/B_r：Q_i 携三个片上量逐块更新', { size: 10 }));
  body.push(cap(36, 354, '块大小：B_c = ⌈M/(4d)⌉、B_r = min(⌈M/(4d)⌉, d)；d = 64、M ≈ 10⁵ 时 B_c ≈ 390，T = 16384 时 Q 全程重读约 42 趟', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 372, 'causal：对角线右上整块跳过（不算也不读），工作量与 IO 同步减半；前向额外内存只有每行两个标量 m_i, l_i', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 386, 648, 'HBM 流量 O(T²d²/M)（式 17）对 naive Θ(T²)：d = 64、M ≈ 10⁵ 时约 1/25 —— FLOPs 一分未省，省的全是访存', 26, 9.5));
  body.push(cap(36, 430, '反向同样不物化 P：只存 O 与每行 logsumexp L_i，需要 S, P 时按块在片上重算——前向内存从 O(T²) 降到 O(T)', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 446, body, { label: 'FlashAttention tiling：HBM 与片上 SRAM 两区，外循环驻留 K_j V_j、内循环流入 Q_i，S_ij 片上算并按式 15 16 重缩放累加器，内循环末写回 O_i 一次' }).svg();
}

/* ============================================================
 * 4.2 §2（block 0）— SWA 窗口 pattern 与逐层感受野
 * T = 8、w = 3；第 1 层位置 8 看 {6,7,8}，第 2 层经位置 6 覆盖到 4；
 * ρ_L(t) = t − L(w−1) ⇒ R = L(w−1)+1 ≈ L·w；Mistral-7B L=32、w=4096 ⇒ R=131041。
 * ============================================================ */
function swaField() {
  const UID = 'p4swa';
  const body = [gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['field', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 28, '滑窗可见集 V(i) = {i−w+1 .. i}（w = 3）：每多一层，最远可见位置左移 w−1 = 2', { size: 12, color: 'var(--ink-soft)' }));

  // 左：8×8 band pattern
  body.push(gradCard(UID, 'panel', 36, 46, 250, 250, '#cbb98d'));
  body.push(cap(52, 68, '窗口 pattern（T = 8）', { size: 10.5, weight: '650' }));
  const mx = 74, my = 92, cell = 20, gap = 3, N = 8;
  for (let j = 0; j < N; j++) body.push(cap(mx + j * (cell + gap) + cell / 2, 86, String(j + 1), { mono: true, size: 9, anchor: 'middle' }));
  for (let i = 0; i < N; i++) body.push(cap(mx - 8, my + i * (cell + gap) + 15, String(i + 1), { mono: true, size: 9, anchor: 'end' }));
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const on = j <= i && i - j < 3;
      body.push(`<rect class="${on ? 'dia-mx-on sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${((i - j) * 0.08 + i * 0.05).toFixed(2)}"` : ''} x="${mx + j * (cell + gap)}" y="${my + i * (cell + gap)}" width="${cell}" height="${cell}" rx="3"/>`);
    }
  }
  body.push(cap(52, 288, '行 = query · 列 = key（实格可见）', { size: 9 }));

  // 右：逐层覆盖左扩
  body.push(gradCard(UID, 'field', 310, 46, 374, 250, '#cf9d92'));
  body.push(cap(326, 68, '位置 8 的感受野逐层左扩', { size: 10.5, weight: '650' }));
  const rx = 372, rw = 32, rgap = 6, step = rw + rgap;
  body.push(cap(654, 88, 'query t = 8', { size: 9.5, anchor: 'middle' }));
  body.push(`<polygon points="654,92 649,100 659,100" fill="var(--seal)"/>`);
  for (let k = 0; k < N; k++) body.push(cap(rx + k * step + rw / 2, 112, String(k + 1), { mono: true, size: 9, anchor: 'middle' }));
  const cover = [5, 3, 1];
  for (let l = 0; l < 3; l++) {
    const y = 120 + l * 42;
    body.push(cap(370, y + 17, `第 ${l + 1} 层`, { size: 10, anchor: 'end' }));
    for (let k = 0; k < N; k++) {
      const on = k >= cover[l];
      body.push(`<rect class="${on ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${(0.4 + l * 0.5).toFixed(1)}"` : ''} x="${rx + k * step}" y="${y}" width="${rw}" height="26" rx="5"/>`);
    }
  }
  body.push(cap(326, 262, '第 ℓ 层读 [t−w+1, t] 的输出 ⇒ ρ_ℓ(t) = ρ_{ℓ−1}(t−w+1)（式 2）', { size: 9.5 }));
  body.push(cap(326, 280, '第 2 层经位置 6 间接覆盖到 4——信息靠层堆叠扩散', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 314, 648, 'ρ_L(t) = t − L(w−1) ⇒ R = L(w−1) + 1 ≈ L·w（式 3）；Mistral-7B：L = 32、w = 4096 ⇒ R = 131041 ≈ 131K', 26, 10));
  body.push(sealCallout(36, 352, 648, '距离超过 L(w−1) 的依赖在计算图里根本没有边——不是近似误差；SWA 承诺局部精确，长程靠层堆叠稀释', 26, 9.5));
  body.push(cap(36, 396, 'cache 封顶：ring buffer 只留最近 w 行，512 MiB 每序列与 T 无关（full cache 在 131072 处是 16 GiB）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 412, body, { label: 'SWA：w=3 的带状可见集与三层堆叠下位置 8 的感受野左扩，感受野公式 R=L(w−1)+1 与 Mistral-7B 的 131041' }).svg();
}

/* ============================================================
 * 4.2 §5（block 1）— NSA 三分支 + 门控合并
 * compression（l=32 步长 d=16）、selection（块分数来自压缩支路 → top-n=16 块，l'=64）、
 * sliding（w=512 原始 K/V）；o = g^cmp·o^cmp + g^slc·o^slc + g^win·o^win（式 11）。
 * t=131072：8192 + 1024 + 512 ≈ 9.7K ≈ 全量 7.4%。
 * ============================================================ */
function nsaBranches() {
  const UID = 'p4nsa';
  const body = [gradDefs(UID, [['cmp', '#f5efe2', '#ece1cb'], ['slc', '#f8ebe6', '#f1d8cf'], ['win', '#ecf0f6', '#dfe6ef'], ['gate', '#f0f0f4', '#e4e4ec'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'NSA：三条支路各管一种分辨率，门控逐头合并——全部可微，与主模型从头联合训练', { size: 12, color: 'var(--ink-soft)' }));
  body.push(chip(310, 44, 100, 34, 'query q_t', { fill: '#f3f1ea', stroke: '#c6c0af', size: 11.5 }));

  const zs = [
    { x: 36, g: 'cmp', stroke: '#cbb98d', name: 'compression', sub: '全局粗粒度', mech: 'MLP 块压缩', msub: '块长 l=32 · 步长 d=16', out: 'o^cmp', osub: '约 t/16 个压缩 key' },
    { x: 260, g: 'slc', stroke: '#cf9d92', name: 'selection', sub: '选择细粒度', mech: 'top-n 块选择', msub: "l'=64 · n=16 · 原始 K/V", out: 'o^slc', osub: '选中块内精确算' },
    { x: 484, g: 'win', stroke: '#aebcd2', name: 'sliding', sub: '局部细粒度', mech: '滑窗', msub: 'w=512 · 原始 K/V', out: 'o^win', osub: '近处不靠打分器' },
  ];
  zs.forEach((z, i) => {
    body.push(gradCard(UID, z.g, z.x, 96, 200, 158, z.stroke));
    body.push(`<text class="dia-title dia-mono" x="${z.x + 14}" y="118" font-size="12">${z.name}</text>`);
    body.push(cap(z.x + 14, 134, z.sub, { size: 9.5 }));
    body.push(chip(z.x + 14, 144, 172, 40, z.mech, { fill: 'var(--paper-raised)', stroke: z.stroke, size: 11 }));
    body.push(cap(z.x + 100, 198, z.msub, { mono: true, size: 9, anchor: 'middle' }));
    body.push(chip(z.x + 40, 208, 120, 34, z.out, { fill: 'var(--paper-raised)', stroke: z.stroke, size: 11.5 }));
    body.push(cap(z.x + 100, 250, z.osub, { size: 8.5, anchor: 'middle' }));
    body.push(edge([360, 78], [z.x + 100, 96], { pulse: true, dur: 1.8, delay: i * 0.2, uid: UID, eid: `q${i}` }));
  });
  // selection 的块分数来自 compression 支路（式 9）
  body.push(edge([236, 164], [260, 164], { dash: true, uid: UID, eid: 'cs' }));
  body.push(cap(248, 156, '式 9', { mono: true, size: 8.5, anchor: 'middle' }));
  

  body.push(gradCard(UID, 'gate', 256, 292, 208, 48, '#b6b6c4', 9));
  body.push(`<text class="dia-title" x="360" y="312" text-anchor="middle" font-size="12">门控合并（MLP + sigmoid）</text>`);
  body.push(`<text class="dia-sub" x="360" y="330" text-anchor="middle" font-size="9">逐头一组 g^cmp / g^slc / g^win · 式 (11)</text>`);
  body.push(chip(520, 298, 90, 36, 'o_t', { fill: '#f3f1ea', stroke: '#c6c0af', size: 12 }));
  [[136, 242], [360, 242], [584, 242]].forEach(([sx, sy], i) => {
    body.push(edge([sx, sy], [330 + i * 30, 292], { pulse: true, dur: 1.8, delay: 1.0 + i * 0.12, uid: UID, eid: `g${i}` }));
  });
  body.push(edge([464, 316], [520, 316], { pulse: true, dur: 1.4, delay: 1.4, uid: UID, eid: 'go' }));
  body.push(arrowHead(520, 316, 1, 0));

  // 每 query key 位：9728 / 131072 ≈ 7.4%（比例条）
  body.push(cap(36, 366, 't = 131072 时每 query 实际读的 key 位（条长 ∝ 位置数，满条 = 全量 131072）：', { size: 10 }));
  const total = 131072, W = 600;
  body.push(`<rect x="36" y="376" width="${W}" height="18" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  const segs = [[8192, '#cbb98d', '压缩 8192'], [1024, '#c4503f', '选择 1024'], [512, '#aebcd2', '滑窗 512']];
  let sx = 36;
  segs.forEach(([v, c, lab], i) => {
    const w = (v / total) * W;
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.2).toFixed(2)}" x="${sx}" y="376" width="${w.toFixed(1)}" height="18" rx="2" fill="${c}"/>`);
    sx += w;
  });
  body.push(cap(sx + 10, 389, '≈ 9.7K = 全量的 7.4%', { mono: true, size: 10, weight: '650', color: 'var(--seal-deep)' }));
  // 分段图例（色 → 支路）
  body.push(`<rect x="36" y="402" width="12" height="12" rx="3" fill="#cbb98d"/>`);
  body.push(cap(52, 412, 'compression 压缩', { size: 9 }));
  body.push(`<rect x="180" y="402" width="12" height="12" rx="3" fill="#c4503f"/>`);
  body.push(cap(196, 412, 'selection 选择', { size: 9 }));
  body.push(`<rect x="320" y="402" width="12" height="12" rx="3" fill="#aebcd2"/>`);
  body.push(cap(336, 412, 'sliding 滑窗', { size: 9 }));
  body.push(cap(36, 430, '压缩 8192（t/16）+ 选择 1024（16×64）+ 滑窗 512；compression 项仍随 t 线性涨——NSA 对全局是稀释，不是删除', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 448, 'selection 块长 64 对齐 tensor core tile；GQA 组内共享同一份块选择，选中块整块载入、一次 gather-matmul 服务全组', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 466, '块分数 = 压缩支路真实 attention 权重的聚合（式 9）——选择器与主路共享梯度信号，这是 native 的第一层含义', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 482, body, { label: 'NSA 三分支：compression 块压缩、selection 用压缩支路权重选 top-16 块、sliding 最近 512，门控逐头合并；每 query key 位 9.7K 占全量 7.4% 的比例条' }).svg();
}

/* ============================================================
 * 4.2 §6（block 2）— DSA：lightning indexer → top-2048 → MLA
 * cache 全量驻留 576 元素/token/层，只 gather 选中行；
 * decode（61 层，t=131072）：144 MB/步 vs 全量 9.2 GB/步（1.5625%）。
 * ============================================================ */
function dsaIndexer() {
  const UID = 'p4dsa';
  const body = [gradDefs(UID, [['idx', '#ecf0f6', '#dfe6ef'], ['cache', '#f5efe2', '#ece1cb'], ['mla', '#f9eeea', '#f1d8cf'], ['seal', '#c4503f', '#a83228']])];
  const hot = new Set([2, 5, 9, 13]);
  body.push(cap(36, 28, 'DSA：轻量打分器对全历史逐 token 打分，取 top-2048；MLA cache 全量驻留，每步只读选中行', { size: 12, color: 'var(--ink-soft)' }));

  body.push(chip(36, 52, 84, 38, 'q_t', { fill: '#f3f1ea', stroke: '#c6c0af', size: 12 }));
  body.push(gradCard(UID, 'idx', 160, 44, 220, 54, '#aebcd2', 9));
  body.push(`<text class="dia-title" x="270" y="66" text-anchor="middle" font-size="12">lightning indexer</text>`);
  body.push(`<text class="dia-sub dia-mono" x="270" y="84" text-anchor="middle" font-size="9">H^I 个小维度头 · ReLU 打分 · 可 FP8</text>`);
  body.push(edge([120, 71], [160, 71], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'q' }));
  body.push(arrowHead(160, 71, 1, 0));

  body.push(cap(410, 44, '对全部历史逐 token 打分 I_{t,s}（式 12）', { mono: true, size: 9.5 }));
  for (let s = 0; s < 16; s++) {
    const on = hot.has(s);
    body.push(`<rect class="${on ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${(0.5 + s * 0.04).toFixed(2)}"` : ''} x="${410 + s * 17}" y="52" width="14" height="26" rx="3"/>`);
  }
  body.push(edge([380, 71], [410, 65], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 's' }));
  body.push(cap(410, 94, '朱砂格 = 分数高的位置（示意）', { size: 9 }));

  body.push(gradCard(UID, 'idx', 560, 116, 124, 48, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="622" y="136" text-anchor="middle" font-size="12">TopK</text>`);
  body.push(`<text class="dia-sub dia-mono" x="622" y="154" text-anchor="middle" font-size="9">K = 2048 → S_t</text>`);
  body.push(edge([640, 78], [622, 116], { pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 't' }));
  body.push(arrowHead(622, 116, 0, 1));

  body.push(gradCard(UID, 'cache', 36, 196, 470, 116, '#cbb98d'));
  body.push(cap(52, 218, 'MLA cache 全量驻留：c^KV [512] + k^R [64] / token / 层', { size: 10.5, weight: '650' }));
  for (let s = 0; s < 16; s++) {
    const on = hot.has(s);
    body.push(`<rect class="${on ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${(1.2 + s * 0.04).toFixed(2)}"` : ''} x="${52 + s * 27}" y="230" width="23" height="28" rx="4"/>`);
  }
  body.push(cap(52, 280, '存量不变：全量 576 元素 / token 仍驻留，选中是每步的运行时行为', { size: 9.5 }));
  body.push(cap(52, 298, 'indexer 自带一份小维 key cache（d_I 维 FP8 / token），字节远小于主 cache', { size: 9, color: 'var(--ink-faint)' }));

  const gatherD = 'M 622 164 C 600 196, 540 216, 480 236';
  body.push(`<path class="dia-edge dash" d="${gatherD}"/>`);
  body.push(easePulse(gatherD, 1.1, 2.2));
  body.push(arrowHead(480, 236, -1, 0.4));
  body.push(cap(500, 186, '只 gather 选中 2048 行', { size: 9.5 }));

  body.push(gradCard(UID, 'mla', 530, 240, 154, 52, '#cf9d92', 9));
  body.push(`<text class="dia-title" x="607" y="262" text-anchor="middle" font-size="12">MLA 主路</text>`);
  body.push(`<text class="dia-sub" x="607" y="280" text-anchor="middle" font-size="9">只在 S_t 上算（4.1 式 9/10）</text>`);
  body.push(edge([506, 258], [530, 262], { pulse: true, dur: 1.6, delay: 1.5, uid: UID, eid: 'm', strong: true }));
  body.push(arrowHead(530, 262, 1, 0));
  body.push(chip(600, 306, 84, 32, 'o_t', { fill: '#f3f1ea', stroke: '#c6c0af', size: 12 }));
  body.push(edge([607, 292], [642, 306], { pulse: true, dur: 1.4, delay: 1.8, uid: UID, eid: 'o' }));

  // decode 每步读取：144 MB vs 9.2 GB（比例条）
  body.push(cap(36, 356, 'decode 每步主路读取（61 层，t = 131072）——条长 ∝ 字节，满条 = 全量 9.2 GB：', { size: 10 }));
  body.push(`<rect x="36" y="366" width="600" height="16" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="36" y="366" width="${(144 / 9420) * 600}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(60, 396, '选中 2048 行 ≈ 144 MB / 步（1.5625%）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(636, 396, '全量 131072 行 ≈ 9.2 GB / 步', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(36, 418, '训练 / prefill：主 attention O(T²) → O(T·K)；indexer 打分 O(T²d_I) 但 d_I 小、可 FP8——减的是带宽与 FLOPs，不是存量', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 430, 648, '坑：indexer 的 RoPE 用 non-interleaved 布局、MLA 主路用 interleaved——同一模型里两种配对并存，kernel 里混用即写错', 26, 9.5));
  return scene(720, 470, body, { label: 'DSA：indexer 全历史打分取 top-2048，MLA cache 全量驻留只 gather 选中行；decode 每步 144 MB 对全量 9.2 GB 的比例条与 RoPE 布局坑' }).svg();
}

/* ============================================================
 * 4.3 §3（block 0）— 同一状态方程的三种算图
 * parallel（式 4，T×T 掩码核矩阵）；recurrent（式 8，逐步 rank-1 写入）；
 * chunkwise（§8，C×C 块链，块间只传状态）。T = 6、C = 3 示意。
 * ============================================================ */
function threeGraphs() {
  const UID = 'p4lin';
  const body = [gradDefs(UID, [['par', '#ecf0f6', '#dfe6ef'], ['rec', '#f5efe2', '#ece1cb'], ['chk', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 28, '同一状态方程的三种算图：训练走 chunkwise、decode 走 recurrent——输出逐位置相等（浮点累加序除外）', { size: 12, color: 'var(--ink-soft)' }));

  const zs = [
    { x: 36, g: 'par', stroke: '#aebcd2', name: 'parallel', sub: '式 (4) · 短序列' },
    { x: 256, g: 'rec', stroke: '#cbb98d', name: 'recurrent', sub: '式 (8) · decode' },
    { x: 476, g: 'chk', stroke: '#cf9d92', name: 'chunkwise', sub: '§8 · 训练主力' },
  ];
  zs.forEach((z) => {
    body.push(gradCard(UID, z.g, z.x, 46, 208, 210, z.stroke));
    body.push(`<text class="dia-title dia-mono" x="${z.x + 14}" y="68" font-size="12">${z.name}</text>`);
    body.push(cap(z.x + 14, 84, z.sub, { size: 9.5 }));
  });

  // parallel：6×6 下三角掩码核矩阵
  const mx = 74, my = 98, cell = 16, gap = 3;
  for (let i = 0; i < 6; i++) {
    for (let j = 0; j < 6; j++) {
      const on = j <= i;
      body.push(`<rect class="${on ? 'dia-mx-on sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${((i + j) * 0.07).toFixed(2)}"` : ''} x="${mx + j * (cell + gap)}" y="${my + i * (cell + gap)}" width="${cell}" height="${cell}" rx="3"/>`);
    }
  }
  body.push(cap(50, 222, 'T×T 掩码核矩阵 · 两次大 matmul', { size: 9.5 }));
  body.push(cap(50, 240, '最大对象 T×T（2.3 §7 的内存）', { size: 9, color: 'var(--ink-faint)' }));

  // recurrent：t1..t6 串行链 + 常驻状态
  for (let k = 0; k < 6; k++) {
    const x = 270 + k * 31;
    body.push(chip(x, 98, 26, 26, `t${k + 1}`, { fill: 'var(--paper-raised)', stroke: '#cbb98d', size: 9.5 }));
    if (k > 0) body.push(edge([x - 5, 111], [x, 111], { pulse: true, dur: 1.2, delay: k * 0.3, uid: UID, eid: `r${k}` }));
  }
  body.push(gradCard(UID, 'rec', 270, 148, 180, 44, '#cbb98d', 9));
  body.push(`<text class="dia-title dia-mono" x="360" y="167" text-anchor="middle" font-size="12">S_t（d_v×d_k）</text>`);
  body.push(`<text class="dia-sub" x="360" y="184" text-anchor="middle" font-size="9">定长常驻，与 T 无关</text>`);
  body.push(edge([436, 124], [420, 148], { pulse: true, dur: 1.4, delay: 2.0, uid: UID, eid: 'rw' }));
  body.push(cap(270, 212, '每步 rank-1 写入 v_tφ(k_t)ᵀ', { mono: true, size: 9 }));
  body.push(cap(270, 230, '每 token O(d_v·d_k) FLOPs', { size: 9.5 }));
  body.push(cap(270, 246, 'T 步串行——训练不能这么跑', { size: 9, color: 'var(--seal-deep)' }));

  // chunkwise：C×C 块链，块间只传状态
  body.push(chip(490, 98, 74, 40, 'C×C', { fill: 'var(--paper-raised)', stroke: '#cf9d92', size: 11.5 }));
  body.push(chip(588, 98, 74, 40, 'C×C', { fill: 'var(--paper-raised)', stroke: '#cf9d92', size: 11.5 }));
  body.push(cap(490, 152, '块内 matmul 并行', { size: 9 }));
  body.push(edge([564, 118], [588, 118], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'cw' }));
  body.push(arrowHead(588, 118, 1, 0));
  body.push(cap(670, 122, '…', { mono: true, size: 14 }));
  body.push(cap(490, 176, '块间只传一份 S（d_v×d_k）', { size: 9.5 }));
  body.push(cap(490, 212, '串行步数 T → T/C', { size: 9.5 }));
  body.push(cap(490, 230, 'T = 6、chunk 长 C = 3 示意', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(490, 246, 'C 典型取 64 档', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 274, 648, 'decode 对照（单头，d = 128、bf16、t = 131072）：状态 32 KiB 定长 vs KV cache 64 MiB 且每步全量读出 —— 2048 倍', 26, 10));
  body.push(cap(36, 318, '训练侧也不是全前缀 cumsum：那要为每个位置物化一份状态（T = 8192 时 256 MiB）；chunkwise 块内并行、块间只传一份状态', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 334, body, { label: 'linear attention 的 parallel、recurrent、chunkwise 三种算图：T×T 掩码矩阵、逐步 rank-1 写入定长状态、C×C 块链块间传状态；decode 状态 32 KiB 对 cache 64 MiB' }).svg();
}

/* ============================================================
 * 4.4 §3（block 0）— Qwen3-Next 一个周期：3 GDN + 1 gated attention
 * 12 × (3 × (GDN → MoE) → 1 × (Gated Attention → MoE))；48 层 = 36 GDN + 12 full；
 * GDN 状态 32×128×128 = 1 MiB/层；gated attention KV 2×2×256 = 1024 元素/token（2 KiB/层）。
 * ============================================================ */
function hybridPeriod() {
  const UID = 'p4hyb';
  const body = [gradDefs(UID, [['lin', '#f0f0f4', '#e4e4ec'], ['full', '#f9eeea', '#f1d8cf'], ['moe', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'Qwen3-Next 的一个周期（4 层）：三个 GDN 打头、一个 gated attention 收尾，每个 mixer 后都跟 MoE', { size: 12, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 36, 44, 648, 150, '#cbb98d'));
  body.push(cap(52, 66, '一个周期（model card 布局重绘）', { size: 9.5 }));
  body.push(`<text class="dia-mono" x="668" y="68" text-anchor="end" font-size="13" font-weight="650" fill="var(--ink)">× 12</text>`);

  for (let p = 0; p < 4; p++) {
    const x0 = 52 + p * 156;
    const isFull = p === 3;
    body.push(gradCard(UID, isFull ? 'full' : 'lin', x0, 80, 78, 46, isFull ? '#cf9d92' : '#b6b6c4', 9));
    body.push(`<text class="dia-title" x="${x0 + 39}" y="99" text-anchor="middle" font-size="${isFull ? 10.5 : 12}">${isFull ? 'Gated Attn' : 'GDN'}</text>`);
    body.push(`<text class="dia-sub" x="${x0 + 39}" y="116" text-anchor="middle" font-size="8.5">${isFull ? 'full · 带输出门' : 'linear · 定长状态'}</text>`);
    body.push(gradCard(UID, 'moe', x0 + 84, 80, 62, 46, '#aebcd2', 9));
    body.push(`<text class="dia-title dia-mono" x="${x0 + 115}" y="99" text-anchor="middle" font-size="11.5">MoE</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x0 + 115}" y="116" text-anchor="middle" font-size="8.5">top-10</text>`);
    body.push(edge([x0 + 78, 103], [x0 + 84, 103], { pulse: true, dur: 1.2, delay: p * 0.45 + 0.15, uid: UID, eid: `in${p}` }));
    if (p > 0) body.push(edge([x0 - 10, 103], [x0, 103], { pulse: true, dur: 1.2, delay: p * 0.45, uid: UID, eid: `bt${p}` }));
  }
  body.push(cap(52, 152, 'GDN 层：状态 32×128×128 固定 = 1 MiB / 层，与 T 无关', { size: 9.5 }));
  body.push(cap(52, 170, 'Gated Attn 层：KV 2×2×256 = 1024 元素 / token = 2 KiB / 层，随 T 线性', { size: 9.5 }));
  body.push(cap(400, 152, 'MoE：512 experts · top-10 · 1 shared', { size: 9.5 }));
  body.push(cap(400, 170, '输出门：o_t = σ(W_g u_t) ⊙ attn_t（式 2）', { size: 9.5 }));

  body.push(sumBar(36, 212, 648, '48 层 = 12 ×（3 GDN + 1 gated attention）；config 字段 full_attention_interval = 4', 26, 10.5));
  // 斜率对比（比例条）：全 full 反事实 96 KiB/token vs hybrid 24 KiB/token
  body.push(cap(36, 262, 'decode 内存线性项（每 token，12 层 full vs 48 层全 full 反事实）——条长 ∝ KiB：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 272, label: '48 层全 full', value: 96, max: 96, w: 250, tone: '#c9c4b8', labelW: 120, suffix: ' KiB/token' }));
  body.push(pbar(UID, { x: 36, y: 296, label: '3:1 hybrid', value: 24, max: 96, w: 250, grad: null, tone: '#c4503f', delay: 0.25, labelW: 120, suffix: ' KiB/token', hot: true }));
  body.push(cap(500, 283, '斜率 ÷ (r+1) = 1/4（式 1）', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(500, 301, '省的是斜率，不是截距：', { size: 9.5 }));
  body.push(cap(500, 317, '36 MiB 固定状态仍在', { size: 9.5 }));
  body.push(cap(36, 344, '窗长 262144 时线性项 6.0 GiB，全 full 反事实 24 GiB；固定项 36 MiB 在几千 token 后就被线性项超过（§7）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 360, body, { label: 'Qwen3-Next 层周期：三个 GDN 加 MoE 与一个 gated attention 加 MoE 重复 12 次；GDN 状态 1 MiB 定长、full 层 KV 2 KiB 每 token，斜率降为四分之一' }).svg();
}

/* ============================================================
 * 4.5 §6.1（block 0）— MTP 模块流（D = 1，位置 i）
 * h_i[d] 与 Emb(t_{i+1})[d] 各经 RMSNorm → 拼接[2d] → M₁ → [d] → TRM₁ → h_i¹[d]
 * → OutHead → P¹_{i+2}[V]（式 19/20）；Emb 与 OutHead 与主模型共享。
 * ============================================================ */
function mtpFlow() {
  const UID = 'p4mtp';
  const body = [gradDefs(UID, [['in', '#f3f1ea', '#e9e5da'], ['norm', '#ecf2ec', '#dfe9df'], ['op', '#f0f0f4', '#e4e4ec'], ['proj', '#ecf0f6', '#dfe6ef'], ['out', '#f9eeea', '#f1d8cf']])];
  body.push(cap(36, 28, 'DeepSeek-V3 MTP 模块（D = 1，位置 i）：预测条件始终是真实前缀——模块吃 h^{k−1} 与 Emb(t_{i+k})（式 19）', { size: 11.5, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 12) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 9));
    body.push(`<text class="dia-title${/^[A-Za-z_]/.test(title) ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('in', 36, 48, 160, 50, '#c6c0af', 'h_i [d]', 'backbone 输出');
  card('in', 280, 48, 200, 50, '#c6c0af', 'Emb(t_{i+1}) [d]', '真实下一 token · 与主模型共享', 11);
  card('norm', 36, 126, 160, 34, '#a9bfa9', 'RMSNorm', null, 11.5);
  card('norm', 280, 126, 200, 34, '#a9bfa9', 'RMSNorm', null, 11.5);
  card('op', 170, 190, 120, 46, '#b6b6c4', '拼接', '[2d]');
  card('proj', 330, 190, 96, 46, '#aebcd2', 'M₁', '2d → d');
  card('op', 466, 190, 104, 46, '#b6b6c4', 'TRM₁', '完整 block');
  card('in', 610, 190, 74, 46, '#c6c0af', 'h_i¹', '[d]');
  card('proj', 466, 264, 124, 46, '#aebcd2', 'OutHead', '与主模型共享', 11.5);
  card('out', 620, 264, 64, 46, '#cf9d92', 'P¹_{i+2}', '[V]', 10.5);

  body.push(edge([116, 98], [116, 126], { pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'a' }));
  body.push(edge([380, 98], [380, 126], { pulse: true, dur: 1.2, delay: 0.1, uid: UID, eid: 'b' }));
  body.push(edge([116, 160], [200, 190], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'c' }));
  body.push(edge([380, 160], [260, 190], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(edge([290, 213], [330, 213], { pulse: true, dur: 1.2, delay: 0.55, uid: UID, eid: 'e' }));
  body.push(edge([426, 213], [466, 213], { pulse: true, dur: 1.2, delay: 0.7, uid: UID, eid: 'f' }));
  body.push(edge([570, 213], [610, 213], { pulse: true, dur: 1.2, delay: 0.85, uid: UID, eid: 'g' }));
  body.push(edge([647, 236], [560, 264], { pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'h' }));
  body.push(edge([590, 287], [620, 287], { pulse: true, dur: 1.2, delay: 1.1, uid: UID, eid: 'i' }));
  body.push(arrowHead(620, 287, 1, 0));
  body.push(cap(200, 116, '两路各归一化再拼接', { size: 9 }));
  body.push(cap(170, 254, '链式输入补上「真实 t+k 嵌入」这一环（Medusa 并行头拿不到）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 330, 648, 'L_MTP = (λ/D) Σ_k CE(P^k_{i+k+1}, t_{i+k+1})（式 21）：监督信号加密，表示被迫编码更长程的可预测结构', 26, 10));
  body.push(cap(36, 374, '梯度经式 (19) 回传到 backbone：主模型同时被下一 token 与次一 token 两个目标训练；Emb 与 OutHead 共享，词表两侧也被训练', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 388, 648, '推理时两条路：模块整体丢弃恢复标准 AR，或翻作 self-speculative 草稿头——V3 第二 token 接受率 85–90%（§6.2）', 26, 9.5));
  return scene(720, 428, body, { label: 'MTP 模块流：h_i 与真实下一 token 嵌入各经 RMSNorm 拼接，过 M₁ 与 TRM₁ 得 h_i¹，经共享 OutHead 预测次一 token；训练加密监督、推理可作草稿头' }).svg();
}

/* ============================================================
 * 4.6 §3.2（block 0）— Ring Attention：Q 驻留、KV 环流
 * 设备 p 常驻 Q_p（T/P 行）与 KV_p；第 r 步 online softmax 累算 running (m,l,acc)，
 * 同时把 KV 块发给 p+1、接收 p−1 的下一块；P 步轮转后每个 Q 块见完全部 KV。
 * ============================================================ */
function ringAttention() {
  const UID = 'p4rng';
  const body = [gradDefs(UID, [['dev', '#fbf7ef', '#f4ecdd'], ['q', '#f3f1ea', '#e9e5da'], ['kv', '#f5efe2', '#ece1cb'], ['ctr', '#f9eeea', '#f1d8cf']])];
  body.push(cap(36, 28, 'Ring Attention：Q 块驻留本设备，KV 块沿环流转——P 步之后每个 Q 块见完全部 KV', { size: 12, color: 'var(--ink-soft)' }));

  const devs = [{ x: 40, y: 48, p: 0 }, { x: 460, y: 48, p: 1 }, { x: 460, y: 228, p: 2 }, { x: 40, y: 228, p: 3 }];
  devs.forEach((d) => {
    body.push(gradCard(UID, 'dev', d.x, d.y, 180, 100, '#cbb98d'));
    body.push(cap(d.x + 14, d.y + 20, `设备 ${d.p}`, { size: 10.5, weight: '650' }));
    body.push(chip(d.x + 14, d.y + 30, 68, 32, `Q${SUBS[d.p]}`, { fill: 'url(#' + UID + '-q)', stroke: '#c6c0af', size: 11.5 }));
    body.push(chip(d.x + 96, d.y + 30, 68, 32, `KV${SUBS[d.p]}`, { fill: 'url(#' + UID + '-kv)', stroke: '#cbb98d', size: 11.5 }));
    body.push(cap(d.x + 14, d.y + 82, 'Q 常驻 T/P 行 · KV 每步换一块', { size: 8.5 }));
  });
  // KV 环流（顺时针）
  body.push(edge([220, 94], [460, 94], { pulse: true, dur: 2.4, delay: 0, uid: UID, eid: 'r0' }));
  body.push(arrowHead(460, 94, 1, 0));
  body.push(edge([600, 148], [600, 228], { pulse: true, dur: 2.4, delay: 0.6, uid: UID, eid: 'r1' }));
  body.push(arrowHead(600, 228, 0, 1));
  const ringB = 'M 624 274 C 640 318, 560 340, 500 340 L 240 340 C 212 340, 204 336, 204 328';
  body.push(`<path class="dia-edge" d="${ringB}"/>`);
  body.push(easePulse(ringB, 1.2, 2.4));
  body.push(arrowHead(204, 328, 0, -1));
  body.push(edge([160, 228], [160, 148], { pulse: true, dur: 2.4, delay: 1.8, uid: UID, eid: 'r3' }));
  body.push(arrowHead(160, 148, 0, -1));
  body.push(cap(340, 84, 'KV 环流（发送/接收与计算重叠）', { size: 9.5, anchor: 'middle' }));

  body.push(gradCard(UID, 'ctr', 250, 150, 220, 76, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="360" y="174" text-anchor="middle" font-size="11.5">block-attn(Q_p, KV_*)</text>`);
  body.push(`<text class="dia-sub" x="360" y="192" text-anchor="middle" font-size="9.5">+ online softmax 累算（4.1 式 15/16）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="360" y="210" text-anchor="middle" font-size="9.5">running (m, l, acc)</text>`);

  body.push(sumBar(36, 348, 648, '数学逐点不变：与 FlashAttention 同一个分块归一化不变量——块内抗 HBM × 设备间抗单卡显存，两层 tiling 正交叠加', 26, 9.5));
  body.push(cap(36, 392, 'FLOPs 总量不变：O(T²) 拆 P 份并行；单设备内存 O(T/P) + 一块在途 KV；causal 下各设备可见量不同，用均衡切分处理', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 410, '墙一从「单卡内存 + 串行时长」改写为「聚合算力 + 通信带宽」；调度 / overlap / 拓扑映射归 gpu 10.4 / 10.2', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 426, body, { label: 'Ring Attention：四设备各驻留 Q 块与一块 KV，KV 顺时针环流，中心 block-attn 用 online softmax 累算 running m l acc，P 步见完全部 KV' }).svg();
}

/* ============================================================
 * 4.7 §1（block 0）— residual stream 是 read-modify-write 总线
 * x⁽⁰⁾ ═► … ═► x⁽ᴸ⁾ ═► logits；组件写入 a_ℓ, f_ℓ（只加不覆盖）；
 * logit lens：W_U x⁽¹⁾ / W_U x⁽²⁾ / …；ablation = 删去一项；patching = 换成别的输入下的取值。
 * ============================================================ */
function streamBus() {
  const UID = 'p4bus';
  const body = [gradDefs(UID, [['bus', '#f3f1ea', '#e9e5da'], ['lens', '#ecf0f6', '#dfe6ef'], ['wr', '#f0f0f4', '#e4e4ec'], ['out', '#f9eeea', '#f1d8cf']])];
  body.push(cap(36, 28, 'residual stream 是一条只加不覆盖的总线：每个组件读入、算完加回——可读、可删、可换', { size: 12, color: 'var(--ink-soft)' }));

  // 上方：logit lens 读出（虚线 = 观测，不改 stream）
  body.push(cap(36, 56, 'logit lens（§2）：任意中间态乘同一个 W_U 都是合法的词表读出（式 1）', { size: 10 }));
  const lens = [{ x: 150, t: 'W_U x⁽¹⁾', w: 120 }, { x: 310, t: 'W_U x⁽²⁾', w: 120 }, { x: 470, t: 'W_U·RMSNorm(x⁽ᴸ⁾)', w: 180 }];
  lens.forEach((l) => {
    body.push(gradCard(UID, 'lens', l.x, 66, l.w, 34, '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${l.x + l.w / 2}" y="88" text-anchor="middle" font-size="10.5">${l.t}</text>`);
  });

  // 主干总线
  const xs = [{ x: 40, t: 'x⁽⁰⁾' }, { x: 180, t: 'x⁽¹⁾' }, { x: 320, t: 'x⁽²⁾' }, { x: 500, t: 'x⁽ᴸ⁾' }];
  xs.forEach((s) => {
    body.push(gradCard(UID, 'bus', s.x, 138, 70, 44, '#c6c0af', 9));
    body.push(`<text class="dia-title dia-mono" x="${s.x + 35}" y="166" text-anchor="middle" font-size="13">${s.t}</text>`);
  });
  body.push(gradCard(UID, 'out', 610, 138, 74, 44, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="647" y="166" text-anchor="middle" font-size="12">logits</text>`);
  body.push(cap(445, 150, '…', { mono: true, size: 16, anchor: 'middle' }));
  for (let i = 0; i < xs.length - 1; i++) {
    body.push(edge([xs[i].x + 70, 160], [xs[i + 1].x, 160], { pulse: true, dur: 1.6, delay: i * 0.3, uid: UID, eid: `b${i}`, strong: true }));
    body.push(arrowHead(xs[i + 1].x, 160, 1, 0));
  }
  body.push(edge([570, 160], [610, 160], { pulse: true, dur: 1.6, delay: 0.9, uid: UID, eid: 'bl', strong: true }));
  body.push(arrowHead(610, 160, 1, 0));
  body.push(cap(40, 130, '主干：x⁽ᴸ⁾ = x⁽⁰⁾ + Σ a_ℓ + Σ f_ℓ', { size: 9 }));

  // lens 虚线读出
  body.push(edge([215, 138], [210, 100], { dash: true, uid: UID, eid: 'r1' }));
  body.push(edge([355, 138], [370, 100], { dash: true, uid: UID, eid: 'r2' }));
  body.push(edge([535, 138], [560, 100], { dash: true, uid: UID, eid: 'r3' }));

  // 下方：组件写入（只加不覆盖）
  const wr = [{ x: 150, t: 'a₁', to: 200 }, { x: 250, t: 'f₁', to: 230 }, { x: 450, t: 'a_L, f_L', to: 510, w: 90 }];
  wr.forEach((w) => {
    body.push(gradCard(UID, 'wr', w.x, 218, w.w ?? 60, 30, '#b6b6c4', 8));
    body.push(`<text class="dia-title dia-mono" x="${w.x + (w.w ?? 60) / 2}" y="238" text-anchor="middle" font-size="11">${w.t}</text>`);
    body.push(edge([w.x + (w.w ?? 60) / 2, 218], [w.to, 182], { uid: UID, eid: `w${w.t}` }));
    body.push(arrowHead(w.to, 182, 0, -1));
  });
  body.push(cap(150, 268, '组件写入：只加不覆盖；对冲（写入反向量）是唯一可用的「删除」', { size: 9.5 }));

  body.push(sealCallout(36, 284, 648, 'ablation = 从和中删去一项（测必要性）；patching = 把一项换成它在别的输入下的取值（测充分性）——§6 的 do 算子', 26, 9.5));
  body.push(cap(36, 328, '三个可操作推论都从加法结构长出：中间态可读出（lens）、某项可删去（ablation）、某项可替换（patching）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 344, body, { label: 'residual stream 总线：x0 到 xL 只加不覆盖，组件 a f 从下方写入，logit lens 从上方虚线读出，ablation 删项与 patching 换项' }).svg();
}

/* ============================================================
 * 4.7 §4（block 1）— SAE：把 stream 换成稀疏特征坐标
 * h ∈ R^d → encoder（ReLU/TopK/门控）→ z ∈ R^n（L0 ≪ n）→ decoder D（列 = 特征方向）→ ĥ；
 * loss = ‖h − ĥ‖² + λ‖z‖₁（式 7）。
 * ============================================================ */
function saeFlow() {
  const UID = 'p4sae';
  const body = [gradDefs(UID, [['in', '#f3f1ea', '#e9e5da'], ['enc', '#ecf0f6', '#dfe6ef'], ['dec', '#f5efe2', '#ece1cb'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, '字典学习：把 stream 向量换成稀疏特征坐标（式 6/7；n ≫ d，常见数十至数百倍）', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 12) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 9));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('in', 36, 96, 116, 54, '#c6c0af', 'h ∈ R^d', 'stream 向量');
  card('enc', 196, 90, 160, 66, '#aebcd2', 'encoder', 'ReLU / TopK / 门控');
  card('dec', 470, 202, 174, 50, '#cbb98d', 'decoder D', '列 = 特征方向（单位范数）', 11.5);
  card('in', 196, 202, 116, 50, '#c6c0af', 'ĥ', '重构');

  body.push(cap(400, 84, 'z ∈ R^n · 稀疏（L0 ≪ n）', { mono: true, size: 10 }));
  const hotZ = new Set([2, 7, 11]);
  for (let s = 0; s < 15; s++) {
    const on = hotZ.has(s);
    body.push(`<rect class="${on ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${(0.6 + s * 0.05).toFixed(2)}"` : ''} x="${400 + s * 19}" y="92" width="15" height="36" rx="4"/>`);
  }
  body.push(cap(400, 146, '15 个坐标里只有 3 个非零（示意）', { size: 9 }));
  body.push(cap(400, 162, '每个非零坐标 = 一个特征在此位置的强度', { size: 9, color: 'var(--ink-faint)' }));

  body.push(edge([152, 123], [196, 123], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(196, 123, 1, 0));
  body.push(edge([356, 116], [400, 110], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(`<path class="dia-edge" d="M 681 128 C 681 170, 620 180, 600 202"/>`);
  body.push(easePulse('M 681 128 C 681 170, 620 180, 600 202', 0.7, 1.4));
  body.push(arrowHead(600, 202, 0, 1));
  body.push(edge([470, 227], [312, 227], { pulse: true, dur: 1.4, delay: 1.0, uid: UID, eid: 'd' }));
  body.push(arrowHead(312, 227, -1, 0));
  body.push(edge([254, 202], [120, 150], { dash: true, uid: UID, eid: 'e' }));
  body.push(cap(130, 182, '‖h−ĥ‖²', { mono: true, size: 10 }));

  body.push(sumBar(36, 274, 648, 'loss = ‖h − ĥ‖² + λ‖z‖₁（式 7）：重构保真 × L1 压稀疏；按 λ 扫 Pareto 前沿，按 L0 = ‖z‖₀ 归档', 26, 10));
  body.push(sealCallout(36, 312, 648, '坑：L1 惩罚正比于幅度，会把全部非零 z_i 系统性压小（shrinkage）——TopK（L0 ≡ k）与 JumpReLU 门控（式 8）就是修这个', 26, 9.5));
  body.push(cap(36, 356, 'Gemma Scope 即 JumpReLU：Gemma 2（9B/2B）全部层、逐层三个挂载点，宽度 16K–1M 特征全套开放；单义坐标是学出来的，不是原生坐标', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 372, body, { label: 'SAE：h 经 encoder 得稀疏 z（15 个坐标只有 3 个非零），经 decoder D 重构 ĥ；loss 为重构加 L1，L1 shrinkage 由 TopK 与 JumpReLU 修正' }).svg();
}

/* ============================================================
 * 4.7 §5（block 2）— IOI circuit：三类 head 接力
 * duplicate token heads（早层）标记重复名 → S-inhibition heads（中层）在 END 写抑制
 * → name mover heads（晚层 L9H6/L9H9/L10H0）从 IO（Mary）拷贝名字到 END，经 W_U 抬 logit。
 * ============================================================ */
function ioiCircuit() {
  const UID = 'p4ioi';
  const body = [gradDefs(UID, [['tok', '#f3f1ea', '#e9e5da'], ['dup', '#f5efe2', '#ece1cb'], ['inh', '#ecf0f6', '#dfe6ef'], ['nm', '#f9eeea', '#f1d8cf'], ['out', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 28, '「When Mary and John went to the store, John gave a drink to ___」→ 应填 Mary（IO）', { size: 11.5, color: 'var(--ink-soft)' }));

  const toks = [
    { x: 36, w: 96, t: 'Mary · IO', fill: 'url(#p4ioi-tok)', stroke: '#c6c0af' },
    { x: 146, w: 90, t: 'John · S', fill: 'url(#p4ioi-tok)', stroke: '#c6c0af' },
    { x: 250, w: 44, t: '…', fill: 'var(--paper-sunk)', stroke: 'var(--rule)' },
    { x: 308, w: 110, t: 'John · S 再现', fill: 'url(#p4ioi-dup)', stroke: '#cbb98d' },
    { x: 432, w: 44, t: '…', fill: 'var(--paper-sunk)', stroke: 'var(--rule)' },
    { x: 490, w: 120, t: 'END → ___', fill: 'url(#p4ioi-nm)', stroke: '#cf9d92' },
  ];
  toks.forEach((t) => body.push(chip(t.x, 44, t.w, 36, t.t, { fill: t.fill, stroke: t.stroke, size: 10.5, mono: false })));

  const stages = [
    { g: 'dup', stroke: '#cbb98d', y: 110, title: 'duplicate token heads · 早层', sub: '在 John 第二次出现处标记「此 token 出现过」' },
    { g: 'inh', stroke: '#aebcd2', y: 184, title: 'S-inhibition heads · 中层', sub: '在 END 写入抑制信号，下游对 S 的 attend 下降' },
    { g: 'nm', stroke: '#cf9d92', y: 258, title: 'name mover heads · 晚层', sub: 'L9H6 / L9H9 / L10H0：从 Mary 拷贝名字表征到 END' },
  ];
  stages.forEach((s) => {
    body.push(gradCard(UID, s.g, 300, s.y, 280, 54, s.stroke, 9));
    body.push(`<text class="dia-title" x="440" y="${s.y + 22}" text-anchor="middle" font-size="11.5">${s.title}</text>`);
    body.push(`<text class="dia-sub" x="440" y="${s.y + 41}" text-anchor="middle" font-size="9">${s.sub}</text>`);
  });
  body.push(gradCard(UID, 'out', 300, 332, 280, 46, '#cf9d92', 9));
  body.push(`<text class="dia-title" x="440" y="352" text-anchor="middle" font-size="11.5">经 W_U：logit(Mary) ↑</text>`);
  body.push(`<text class="dia-sub" x="440" y="369" text-anchor="middle" font-size="9">logit(S) 被抑制 ↓（logit lens 逐层可见）</text>`);

  body.push(edge([363, 80], [380, 110], { dash: true, uid: UID, eid: 'mk' }));
  body.push(cap(386, 100, '标记', { size: 9.5 }));
  body.push(edge([440, 164], [440, 184], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'ds' }));
  body.push(arrowHead(440, 184, 0, 1));
  body.push(cap(452, 178, '写入 stream', { size: 9.5 }));
  body.push(edge([440, 238], [440, 258], { pulse: true, dur: 1.4, delay: 0.7, uid: UID, eid: 'sn' }));
  body.push(arrowHead(440, 258, 0, 1));
  body.push(edge([440, 312], [440, 332], { pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 'nl' }));
  body.push(arrowHead(440, 332, 0, 1));

  // Mary（IO 源）绕行左缘拷贝到 name mover
  const cp = 'M 84 80 C 30 124, 26 254, 300 285';
  body.push(`<path class="dia-edge dash" d="${cp}"/>`);
  body.push(easePulse(cp, 0.9, 2.4));
  body.push(arrowHead(300, 285, 1, 0.1));
  body.push(cap(40, 180, '拷贝名字表征', { size: 9.5 }));

  body.push(cap(596, 126, 'LD = logit(IO)', { mono: true, size: 9 }));
  body.push(cap(596, 140, '   − logit(S)', { mono: true, size: 9 }));
  body.push(cap(596, 158, '26 heads / 7 类角色', { size: 9 }));
  body.push(cap(596, 174, '144 heads（GPT-2 small）', { size: 8.5 }));
  body.push(cap(596, 196, '四个动作：定指标 →', { size: 9.5 }));
  body.push(cap(596, 212, '造腐蚀 → patching →', { size: 9.5 }));
  body.push(cap(596, 228, 'knockout 完备性测试', { size: 9.5 }));

  body.push(cap(36, 400, '另有 previous token / induction heads 供流位置与重复信息（3.3 §6 的回路在此复用为原料）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 412, 648, 'backup name movers：主组件被 knockout 后补上——「ablation 后行为仍在」不等于该组件无功能（§5/§6）', 26, 9.5));
  return scene(720, 452, body, { label: 'IOI circuit：duplicate token、S-inhibition、name mover 三类 head 接力，Mary 的名字表征绕左缘拷贝到 END，经 W_U 抬升 logit；backup name mover 的教训' }).svg();
}

/* ============================================================
 * 4.8 §1（block 0）— masked diffusion：前向腐蚀 × 反向联合去掩码
 * t: 0→1 逐位置独立以概率 1−α_t 替换为 [M]（式 1，吸收态）；
 * 反向 f_θ 对全部 [M] 联合预测 → 按调度提交子集 → t 减小（式 2/3）。
 * ============================================================ */
function diffusionMask() {
  const UID = 'p4dif';
  const body = [gradDefs(UID, [['tok', '#f3f1ea', '#e9e5da'], ['ft', '#f9eeea', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, '前向（式 1）：t 从 0 到 1，每个位置独立被替换成吸收态 [M]——一旦掩码永不返回', { size: 12, color: 'var(--ink-soft)' }));

  const tokens = ['天', '气', '很', '好', '我', '们', '出', '去', '玩'];
  const rows = [
    { t: 't = 0.0', y: 48, masked: new Set(), fresh: new Set() },
    { t: 't = 0.3', y: 108, masked: new Set([1, 4, 7]), fresh: new Set([1, 4, 7]), i: 0.4 },
    { t: 't = 0.7', y: 168, masked: new Set([0, 1, 3, 4, 6, 7]), fresh: new Set([0, 3, 6]), i: 0.9 },
    { t: 't = 1.0', y: 228, masked: new Set([0, 1, 2, 3, 4, 5, 6, 7, 8]), fresh: new Set([2, 5, 8]), i: 1.5 },
  ];
  rows.forEach((r) => {
    body.push(cap(36, r.y + 22, r.t, { mono: true, size: 10.5 }));
    tokens.forEach((ch, k) => {
      const x = 104 + k * 60;
      if (!r.masked.has(k)) {
        body.push(chip(x, r.y, 52, 34, ch, { fill: 'url(#' + UID + '-tok)', stroke: '#c6c0af', size: 13, mono: false }));
      } else if (r.fresh.has(k)) {
        body.push(`<rect class="sig-cell" style="--i:${r.i}" x="${x}" y="${r.y}" width="52" height="34" rx="9" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1"/>`);
        body.push(`<text class="sig-cell-text dia-mono" style="--i:${(r.i + 0.1).toFixed(1)}" font-size="11.5" x="${x + 26}" y="${r.y + 22}" fill="var(--seal-deep)" text-anchor="middle">[M]</text>`);
      } else {
        body.push(chip(x, r.y, 52, 34, '[M]', { fill: 'var(--paper-sunk)', stroke: 'var(--rule)', color: 'var(--ink-faint)', size: 11.5 }));
      }
    });
  });

  // [M] 图例：朱砂 = 本步新掩，灰 = 既往已掩
  body.push(`<rect x="36" y="266" width="12" height="12" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1"/>`);
  body.push(cap(52, 276, '本步新掩', { size: 9 }));
  body.push(`<rect x="116" y="266" width="12" height="12" rx="3" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(132, 276, '既往已掩', { size: 9 }));

  // 前向腐蚀方向（左缘下行）/ 反向去掩码（右缘上行）
  body.push(`<line class="dia-edge sig-dashflow" x1="92" y1="58" x2="92" y2="242"/>`);
  body.push(`<polygon points="92,250 86.5,240 97.5,240" fill="var(--ink-soft)"/>`);
  body.push(cap(84, 160, '前向', { size: 9, anchor: 'end' }));
  body.push(`<line class="dia-edge sig-dashflow" x1="668" y1="244" x2="668" y2="60"/>`);
  body.push(`<polygon points="668,52 662.5,62 673.5,62" fill="var(--seal)"/>`);
  body.push(`<text class="dia-cap" font-size="10" transform="rotate(-90 690 156)" x="690" y="156" text-anchor="middle" fill="var(--ink-faint)">反向：联合去掩码（式 2）</text>`);

  body.push(gradCard(UID, 'ft', 250, 282, 240, 50, '#cf9d92', 9));
  body.push(`<text class="dia-title" x="370" y="303" text-anchor="middle" font-size="12">f_θ：双向 Transformer</text>`);
  body.push(`<text class="dia-sub" x="370" y="321" text-anchor="middle" font-size="9">对全部 [M] 位置联合预测干净 token</text>`);
  body.push(edge([370, 262], [370, 282], { pulse: true, dur: 1.6, delay: 1.8, uid: UID, eid: 'f' }));
  body.push(arrowHead(370, 282, 0, 1));
  const rev = 'M 490 307 C 580 307, 640 290, 664 250';
  body.push(`<path class="dia-edge dash" d="${rev}"/>`);
  body.push(easePulse(rev, 2.0, 1.8));
  body.push(cap(500, 286, '按调度提交一个子集 → t 减小', { size: 9.5 }));

  body.push(sealCallout(36, 350, 648, '同步提交的位置按条件独立处理 ⟺ 对精确联合后验的近似——并行度本身就是质量与成本的旋钮', 26, 9.5));
  body.push(sumBar(36, 388, 648, '训练：L = E_{t∼U(0,1)} (1/t) Σ_{i : 被掩} CE(x_0^i, p̃_θ)（式 3）——掩码率本身是被积变量', 26, 10));
  body.push(cap(36, 432, '与 BERT 的 MLM 对照：掩码率固定在 15% vs 这里遍历全部掩码率——diffusion LLM 与 encoder 家族共享大部分训练基础设施', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 448, body, { label: 'masked diffusion：四档掩码率下 [M] 逐步吞掉序列，左缘前向腐蚀、右缘反向去掩码，f_θ 双向联合预测后按调度提交子集' }).svg();
}

/* ============================================================
 * 4.1 §1（afterHeading）— 两个开销，两条战线
 * KV cache：Llama-3.1-8B 满窗 131072 单序列 16 GiB、B=32 即 512 GiB（权重 16 GB）；
 * scores 物化：T=131072 单序列单层 2 TiB。两条战线正交、可叠加。
 * ============================================================ */
function twoFronts() {
  const UID = 'p4tf';
  const body = [gradDefs(UID, [['kv', '#f5efe2', '#ece1cb'], ['sc', '#f8ebe6', '#f1d8cf'], ['fix', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'decoder 的两个开销互不相干：一个卡在「存多少」，一个卡在「算的时候中间矩阵放哪」', { size: 12, color: 'var(--ink-soft)' }));

  body.push(statCard(UID, 'kv', 36, 46, 316, 56, '#cbb98d', 'KV cache（decode 侧）', '每 token 每层都要存下键值', '16 GiB', '单序列满窗 131072'));
  body.push(cap(52, 124, 'bytes = 2 L H_kv d_head T B b（2.4 式 9）', { mono: true, size: 10 }));
  body.push(cap(52, 144, 'L 由架构定，T、B 由负载定，b 的量化归 inference 2.3', { size: 9.5 }));
  body.push(pbar(UID, { x: 52, y: 156, label: 'B = 1', value: 16, max: 512, w: 170, grad: 'kv', labelW: 62, suffix: ' GiB' }));
  body.push(pbar(UID, { x: 52, y: 180, label: 'B = 32', value: 512, max: 512, w: 170, grad: 'seal', delay: 0.2, labelW: 62, suffix: ' GiB', hot: true }));
  body.push(cap(52, 212, '权重仍是 16 GB——cache 反超权重一个量级', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'fix', 52, 224, 284, 40, '#a9bfa9', 8));
  body.push(cap(66, 241, '本章动 H_kv · d_head 这一项：', { size: 9.5 }));
  body.push(cap(66, 257, 'MQA（→1）· GQA（→H_q/g）· MLA（低秩 latent）', { size: 9.5, weight: '650' }));

  body.push(statCard(UID, 'sc', 368, 46, 316, 56, '#cf9d92', 'scores 物化（训练 / prefill 侧）', '朴素实现把 S 与 P 各存一份 [B,H,T,T]', '2 TiB', '单序列单层，T = 131072', true));
  body.push(cap(384, 124, '任何单卡装不下，且训练反向要用、不能算完即弃', { size: 9.5 }));
  body.push(cap(384, 144, '这项开销与 cache 无关：decode 从不物化 T×T', { size: 9.5 }));
  body.push(cap(384, 168, '物化路径：QKᵀ 算出 S → 写 HBM → 读回 softmax', { size: 9.5 }));
  body.push(cap(384, 186, '→ P 写回 HBM → 再读回算 PV（四趟往返）', { size: 9.5 }));
  body.push(gradCard(UID, 'fix', 384, 224, 284, 40, '#a9bfa9', 8));
  body.push(cap(398, 241, 'FlashAttention：分块 + online softmax，', { size: 9.5 }));
  body.push(cap(398, 257, 'scores 永不落 HBM，输出逐点相同', { size: 9.5, weight: '650' }));

  body.push(sealCallout(36, 286, 648, '两条战线正交：KV 压缩改「存什么」，FlashAttention 改「怎么算」——可以叠加，DeepSeek-V3 就是 MLA + FlashAttention', 26, 9.5));
  body.push(cap(36, 330, '本章数值设定：cache 实例用 8B 档 Llama 形态（32 层、GQA-8、head 维 128、bf16）；MLA 段用 DeepSeek-V3 config，IO 段用 A100', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 346, body, { label: '两个开销两条战线：KV cache 单序列 16 GiB、32 并发 512 GiB 对权重 16 GB；scores 物化单层 2 TiB；前者压 H_kv d_head，后者用 FlashAttention 不落 HBM' }).svg();
}

/* ============================================================
 * 4.1 §4.1（afterHeading）— RoPE 与低秩压缩的冲突：三条出路逐一封死
 * s_{t,n} = ⟨q_t, R_{n−t} W^UK c_n⟩（式 4）；R 卡在中间且逐位置不同。
 * ============================================================ */
function ropeConflict() {
  const UID = 'p4rc';
  const body = [gradDefs(UID, [['q', '#f3f1ea', '#e9e5da'], ['rot', '#f8ebe6', '#f1d8cf'], ['proj', '#ecf0f6', '#dfe6ef'], ['lat', '#f5efe2', '#ece1cb']])];
  body.push(cap(36, 28, '想只缓存压缩态 c_n，decode 时再展开——旋转矩阵卡在展开与压缩之间，且每个位置都不一样', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 's_{t,n} = ⟨R_t q_t, R_n W^UK c_n⟩ = ⟨q_t, R_{n−t} W^UK c_n⟩（式 4，第二步用 2.5 式 13 的内积不变性）', 26, 10));

  // 节点按式 4 顺序：q_t · R_{n−t} · W^UK · c_n（R 朱砂高亮 = 卡点）；数据流见图内箭头
  const seq = [
    { x: 60, w: 100, g: 'q', stroke: '#c6c0af', t: 'q_t', s: '当前 query' },
    { x: 220, w: 130, g: 'rot', stroke: '#cf9d92', t: 'R_{n−t}', s: '逐位置不同 · 卡点' },
    { x: 410, w: 120, g: 'proj', stroke: '#aebcd2', t: 'W^UK', s: '上投影（固定）' },
    { x: 590, w: 94, g: 'lat', stroke: '#cbb98d', t: 'c_n', s: '缓存的 latent' },
  ];
  seq.forEach((n, i) => {
    body.push(gradCard(UID, n.g, n.x, 92, n.w, 52, n.stroke, 9));
    body.push(`<text class="dia-title dia-mono" x="${n.x + n.w / 2}" y="113" text-anchor="middle" font-size="12">${n.t}</text>`);
    body.push(`<text class="dia-sub" x="${n.x + n.w / 2}" y="132" text-anchor="middle" font-size="9"${i === 1 ? ' fill="var(--seal-deep)"' : ''}>${n.s}</text>`);
  });
  // 数据流按真实计算方向：c_n → W^UK → R_{n−t}，q_t 作为内积第二操作数汇入 R（节点仍按式 4 顺序排）
  body.push(edge([590, 118], [530, 118], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'c3' }));
  body.push(arrowHead(530, 118, -1, 0));
  body.push(edge([410, 118], [350, 118], { pulse: true, dur: 1.4, delay: 0.6, uid: UID, eid: 'c2' }));
  body.push(arrowHead(350, 118, -1, 0));
  body.push(edge([160, 118], [220, 118], { pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'c1' }));
  body.push(arrowHead(220, 118, 1, 0));
  body.push(cap(36, 166, '节点按式 4 顺序排，箭头是真实数据流：c_n 先经 W^UK 展开、再经 R_{n−t} 旋转，与 q_t 汇合做内积', { size: 9.5, color: 'var(--ink-faint)' }));

  const dead = [
    ['缓存展开并旋转后的 k_n', 'k_n = R_n W^UK c_n 是 H_kv·d_head 全尺寸——压缩白做'],
    ['把旋转预先折进压缩矩阵', '需要逐位置一份 W̃_n = R_n W^UK；cache 里一份 c_n 服务不了全部未来时刻'],
    ['让旋转与压缩换位', '要 R_Δ W^UK = W^UK R_Δ 对全部 Δ 成立 ⟹ W^UK 只能逐频率块缩放旋转、不跨块混合'],
  ];
  dead.forEach(([t, s], i) => {
    const y = 184 + i * 56;
    body.push(gradCard(UID, 'rot', 36, y, 648, 48, '#cf9d92', 9));
    body.push(`<text class="dia-title" x="66" y="${y + 20}" font-size="11.5" fill="var(--seal-deep)">✗ 出路 ${i + 1}：${t}</text>`);
    body.push(`<text class="dia-sub" x="66" y="${y + 38}" font-size="9.5">${s}</text>`);
  });
  body.push(cap(36, 366, '第三条的要害：压缩矩阵的全部意义是跨通道全混合（512 维之间任意重组），而换位只允许块内缩放旋转——二者结构性不相容', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 380, 648, '解法是拆开、不交换（§4.2）：内容通道全程不旋转所以能压缩，位置通道全程不压缩所以能旋转；NoPE 则朴素低秩畅通（4.4）', 26, 9.5));
  return scene(720, 420, body, { label: 'RoPE 与低秩压缩冲突：R_{n−t} 卡在 W^UK 与 c_n 之间且逐位置不同，三条出路（缓存展开、预折旋转、换位）逐一封死，解法是 decoupled 拆开' }).svg();
}

/* ============================================================
 * 4.1 §5.2（afterHeading）— online softmax：换基准是恒等变换
 * x = (1,2,5,−1) 分两块 (1,2)|(5,−1)：m 2→5、ℓ 1.368→1.0706，
 * 重缩放因子 e^{2−5} ≈ 0.0498；与整行全局 max 基准逐位相同。
 * ============================================================ */
function onlineSoftmax() {
  const UID = 'p4os';
  const body = [gradDefs(UID, [['b1', '#f5efe2', '#ece1cb'], ['b2', '#f8ebe6', '#f1d8cf'], ['stat', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '整行的 max 拿不到也能做 softmax：维护 running max 与 running 指数和，每来一块换一次基准', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '数值例：一行 logit x = (1, 2, 5, −1)，分两块到达 (1, 2) 与 (5, −1)', { size: 10 }));

  // 块 1
  body.push(gradCard(UID, 'b1', 36, 64, 290, 130, '#cbb98d'));
  body.push(cap(52, 86, '第 1 块：logit (1, 2)', { size: 11, weight: '650' }));
  body.push(chip(52, 96, 52, 30, '1', { fill: 'var(--paper-raised)', stroke: '#cbb98d', size: 12 }));
  body.push(chip(112, 96, 52, 30, '2', { fill: 'var(--paper-raised)', stroke: '#cbb98d', size: 12 }));
  body.push(cap(180, 116, '块内 max = 2', { mono: true, size: 10 }));
  body.push(cap(52, 150, 'm⁽¹⁾ = 2', { mono: true, size: 11, weight: '650' }));
  body.push(cap(52, 170, 'ℓ⁽¹⁾ = e⁻¹ + e⁰ ≈ 0.368 + 1 = 1.368', { mono: true, size: 10 }));
  body.push(cap(52, 186, '以块内 max 2 为基准的指数和', { size: 9 }));

  // 块 2
  body.push(gradCard(UID, 'b2', 394, 64, 290, 130, '#cf9d92'));
  body.push(cap(410, 86, '第 2 块：logit (5, −1)', { size: 11, weight: '650' }));
  body.push(chip(410, 96, 52, 30, '5', { fill: 'var(--seal-wash)', stroke: 'var(--seal)', size: 12, color: 'var(--seal-deep)' }));
  body.push(chip(470, 96, 52, 30, '−1', { fill: 'var(--paper-raised)', stroke: '#cf9d92', size: 12 }));
  body.push(cap(538, 116, '块内 max = 5（更大）', { mono: true, size: 10 }));
  body.push(cap(410, 150, 'm⁽²⁾ = 5', { mono: true, size: 11, weight: '650' }));
  body.push(cap(410, 170, 'ℓ⁽²⁾ = 0.0498 × 1.368 + e⁰ + e⁻⁶', { mono: true, size: 10 }));
  body.push(cap(410, 186, '≈ 0.0681 + 1.0025 = 1.0706', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  // 换基准箭头
  const rs = 'M 326 129 C 350 129, 370 129, 394 129';
  body.push(`<path class="dia-edge strong" d="${rs}"/>`);
  body.push(easePulse(rs, 0.4, 1.6));
  body.push(arrowHead(394, 129, 1, 0));
  body.push(cap(360, 118, '换基准', { size: 9.5, anchor: 'middle' }));
  body.push(cap(360, 148, '× e^{2−5}', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 164, '≈ 0.0498', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 验证：整行全局 max 基准
  body.push(gradCard(UID, 'ok', 36, 212, 648, 62, '#a9bfa9', 9));
  body.push(cap(52, 234, '直接用整行全局 max 5 验证：e⁻⁴ + e⁻³ + e⁰ + e⁻⁶ ≈ 0.0183 + 0.0498 + 1 + 0.0025 = 1.0706', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(52, 254, '逐位相同——分块只是多付一次「换基准」，和式不变；输出累加器 O 同步重缩放（式 16），走法完全一样', { size: 9.5 }));
  body.push(cap(52, 268, '重缩放因子 e^{m_old − m_new} ≤ 1 只做换基准，每一步都是恒等变换，不引入任何近似', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 292, 648, '归纳不变量：处理完前 j 块，m⁽ʲ⁾ 是已见 logit 的全局 max，ℓ⁽ʲ⁾ = Σ_{s∈U_j} e^{x_s − m⁽ʲ⁾}（式 15）', 26, 10));
  body.push(cap(36, 336, '顺带一个数值性质：所有指数的自变量都不超过 0（基准恒为已见 max），e^{(·)} ≤ 1——overflow 在构造上不可能', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 350, 648, 'FlashAttention 是精确等价、不是近似：与标准 attention 逐点相同，差异只有浮点累加次序（4.2 / 4.3 才是改数学）', 26, 9.5));
  return scene(720, 390, body, { label: 'online softmax 数值例：logit 1 2 5 −1 分两块，running max 2→5、指数和 1.368→1.0706，重缩放因子 0.0498 只换基准，与整行全局 max 结果逐位相同' }).svg();
}

/* ============================================================
 * 4.2 §3（afterHeading）— Gemma 3 的 5:1 混合层
 * 每 6 层一组：前 5 local（w=1024）+ 第 6 global；sliding_window_pattern=6；
 * r = 1/p + 2(p−1)w/(pT) ≈ 0.18（p=6、w=1024、T=131072）；RoPE base local 1e4 / global 1e6。
 * ============================================================ */
function gemmaMix() {
  const UID = 'p4gm';
  const body = [gradDefs(UID, [['loc', '#f5efe2', '#ece1cb'], ['glob', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'Gemma 3：大多数层滑窗（便宜），每 6 层插一个全量层（贵但少）——长程依赖靠周期性的全局层保住', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 46, 648, 106, '#cbb98d'));
  body.push(cap(52, 68, '一组 6 层（sliding_window_pattern = 6：每第 6 层不套窗口）', { size: 10 }));
  for (let k = 0; k < 6; k++) {
    const x = 52 + k * 104;
    const isG = k === 5;
    body.push(gradCard(UID, isG ? 'glob' : 'loc', x, 80, 94, 44, isG ? '#cf9d92' : '#cbb98d', 8));
    body.push(`<text class="dia-title" x="${x + 47}" y="99" text-anchor="middle" font-size="11"${isG ? ' fill="var(--seal-deep)"' : ''}>${isG ? 'global' : 'local'}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 47}" y="115" text-anchor="middle" font-size="8.5">${isG ? 'full causal' : 'SWA w=1024'}</text>`);
    if (k > 0) body.push(edge([x - 10, 102], [x, 102], { pulse: true, dur: 1.2, delay: k * 0.25, uid: UID, eid: `l${k}` }));
  }
  body.push(cap(52, 142, 'local 组先在窗口内局部聚合 → 组末 global 层把汇总广播到全前缀 → 下一组在更新后的表示上再细化', { size: 9.5 }));

  // FLOPs 比例条
  body.push(cap(36, 178, 'attention FLOPs 相对全 dense（式 5：r = 1/p + 2(p−1)w/(pT)，p=6、w=1024、T=131072）——条长 ∝ 比例：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 188, label: '全 dense', value: 100, max: 100, w: 430, tone: '#c9c4b8', labelW: 100, suffix: '%' }));
  body.push(pbar(UID, { x: 36, y: 212, label: '5:1 混合', value: 18, max: 100, w: 430, grad: 'seal', delay: 0.25, labelW: 100, suffix: '% ≈ 0.167 + 0.013', hot: true }));
  body.push(cap(36, 246, '六分之一的全局层把长程依赖保住，attention 总算力仍只有全 dense 的约 18%；cache 由占比 1/p 的 global 层主导', { size: 9.5, color: 'var(--ink-faint)' }));

  // RoPE base 分工
  body.push(statCard(UID, 'loc', 36, 262, 316, 56, '#cbb98d', 'local 层：base 10⁴', '最远距离 = 窗口 1024', '不需要长波长', '波长数十倍覆盖窗口'));
  body.push(statCard(UID, 'glob', 368, 262, 316, 56, '#cf9d92', 'global 层：base 10⁶', '承担全窗 T 的相对距离', '长波长余量', '外推预算全部留给 global 层'));
  body.push(cap(36, 340, '感受野上限被 global 层周期性重置：任意位置到任意 query 的依赖链，最长只需穿过 ≤5 个 local 层加 1 个 global 层', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 354, 648, '同一骨架的不同核：Gemma 3 是 softmax 局部 + softmax 全局；4.4 的 Qwen3-Next / Kimi-Linear 是 linear 局部 + softmax 全局', 26, 9.5));
  return scene(720, 394, body, { label: 'Gemma 3 混合层：一组 6 层前 5 滑窗第 6 全量，attention FLOPs 约为全 dense 的 18%，local 与 global 层 RoPE base 分工 10⁴ 与 10⁶' }).svg();
}

/* ============================================================
 * 4.2 §4（afterHeading）— attention sink：归一化压力的出口
 * 行和恒为 1，没有「全体置零」选项；首 token 是天然无害倾倒点；
 * 驱逐后 p'_s = p_s/(1−p_1)：sink 占九成放大 10 倍、九成九放大 100 倍。
 * ============================================================ */
function sinkExit() {
  const UID = 'p4sk';
  const body = [gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']])];
  body.push(cap(36, 28, 'softmax 每行权重和恒为 1——没有「全体置零」这个选项；无关上下文的质量必须倒给某个位置', { size: 12, color: 'var(--ink-soft)' }));

  // 左：带 sink 的行（π = 0.9）
  body.push(gradCard(UID, 'ok', 36, 46, 316, 128, '#a9bfa9'));
  body.push(cap(52, 68, '保留首 token（sink 占质量 π = 0.9）', { size: 10.5, weight: '650' }));
  body.push(`<rect x="52" y="80" width="284" height="22" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="80" width="255.6" height="22" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(180, 95, 'sink：位置 1（π = 0.9）', { size: 9.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(322, 95, '其余', { size: 8.5, anchor: 'middle' }));
  body.push(cap(52, 122, 'o_t = π·v₁ + (1−π)·v̄_rest（式 6）', { mono: true, size: 10 }));
  body.push(cap(52, 140, 'π→1 且 ‖v₁‖→0 时 o_t→0：这个 head 近似静默', { size: 9.5 }));
  body.push(cap(52, 158, '位置 1 是唯一在所有行、所有层都待在归一化域内的位置', { size: 9, color: 'var(--ink-faint)' }));

  // 右：驱逐 sink 后
  body.push(gradCard(UID, 'bad', 368, 46, 316, 128, '#cf9d92'));
  body.push(cap(384, 68, '驱逐首 token：剩余列等比放大', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(`<rect x="384" y="80" width="284" height="22" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="384" y="80" width="284" height="22" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(cap(526, 95, '原本被压住的一整行低分 key 抬到主导', { size: 9, anchor: 'middle' }));
  body.push(cap(384, 122, "p'_s = p_s / (1 − p_1)（式 7）", { mono: true, size: 10 }));
  body.push(cap(384, 140, '不是「窗口不够大」的检索失败，是归一化结构崩塌', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 158, '表现：文本一超窗、首 token 被驱逐，PPL 立刻爆炸', { size: 9, color: 'var(--ink-faint)' }));

  // 放大倍数（比例条）
  body.push(cap(36, 200, '放大因子 1/(1−p₁)——条长 ∝ 倍数：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 210, label: 'sink 占九成', value: 10, max: 100, w: 430, grad: 'warm', labelW: 110, suffix: '×' }));
  body.push(pbar(UID, { x: 36, y: 234, label: 'sink 占九成九', value: 100, max: 100, w: 430, grad: 'seal', delay: 0.25, labelW: 110, suffix: '×', hot: true }));

  body.push(gradCard(UID, 'ok', 36, 268, 648, 62, '#a9bfa9', 9));
  body.push(cap(52, 290, 'StreamingLLM 处方：cache = 首 4 个 token + 最近 w 个的滑窗；RoPE 按 cache 内坐标重编号', { size: 10.5, weight: '650' }));
  body.push(cap(52, 310, '为什么是 4 不是 1：不同 head 的倾倒方向不同，sink 质量分散在开头若干 token；只保 1 个等于删掉一部分头的出口', { size: 9.5 }));
  body.push(cap(52, 324, '效果：流式到 4M token PPL 稳定（论文数字）；显式替代方案是训练时前置一个专职可学 sink token', { size: 9, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 344, 648, '一切驱逐早期 token 的稀疏 / 流式方案都必须回答「归一化压力往哪倒」；动态方案里 sink 通常天然高分，但那是涌现性质不是保证', 26, 9.5));
  return scene(720, 384, body, { label: 'attention sink：行和恒为 1 迫使质量倒给首 token，驱逐后剩余列按 1/(1−p1) 放大 10 倍或 100 倍；StreamingLLM 保留首 4 个 token 加滑窗' }).svg();
}

/* ============================================================
 * 4.2 §7（afterHeading）— MoBA：query 级块路由
 * 块广告向量 = 块内 key 均值池化；s_i = ⟨q_t, k̄_i⟩；top-k 块入选；
 * 当前块恒选（不占名额）、未来块不进候选；块长 64、top-4 → 256 位置 + 当前块。
 * ============================================================ */
function mobaRoute() {
  const UID = 'p4mb';
  const body = [gradDefs(UID, [['blk', '#f5efe2', '#ece1cb'], ['sel', '#f8ebe6', '#f1d8cf'], ['cur', '#ecf2ec', '#dfe9df'], ['fut', '#eef1f4', '#e2e7ec']])];
  body.push(cap(36, 28, 'MoBA：把 MoE 的路由搬进可见集——历史分块、块即「专家」，query 对每块打分取 top-k', { size: 12, color: 'var(--ink-soft)' }));
  body.push(chip(36, 48, 90, 36, 'query q_t', { fill: '#f3f1ea', stroke: '#c6c0af', size: 11 }));
  body.push(cap(150, 62, '打分只用块内 key 的均值池化向量（零参数）：s_i = ⟨q_t, k̄_i⟩（式 15）', { size: 10 }));
  body.push(cap(150, 80, 'k̄_i = (1/n_b) Σ_{k∈block_i} k —— 一次均值池化加一次内积，可直接套在已训好的模型上', { size: 9.5, color: 'var(--ink-faint)' }));

  // 块行：8 块（示意），选中 4 块 + 当前块恒选 + 未来块屏蔽
  const blocks = [
    { i: 0, state: 'sel', score: 's=0.9' }, { i: 1, state: 'out', score: 's=0.2' },
    { i: 2, state: 'sel', score: 's=0.8' }, { i: 3, state: 'out', score: 's=0.1' },
    { i: 4, state: 'sel', score: 's=0.7' }, { i: 5, state: 'cur', score: '恒选' },
    { i: 6, state: 'fut', score: '未来' }, { i: 7, state: 'fut', score: '未来' },
  ];
  const tone = { sel: ['sel', '#cf9d92'], out: ['blk', '#cbb98d'], cur: ['cur', '#a9bfa9'], fut: ['fut', '#aebcd2'] };
  blocks.forEach((b, k) => {
    const x = 36 + k * 82;
    const [g, stroke] = tone[b.state];
    body.push(gradCard(UID, g, x, 100, 72, 62, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 36}" y="120" text-anchor="middle" font-size="11">块 ${b.i}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 36}" y="137" text-anchor="middle" font-size="9">${b.score}</text>`);
    body.push(`<text class="dia-sub" x="${x + 36}" y="153" text-anchor="middle" font-size="8.5"${b.state === 'sel' ? ' fill="var(--seal-deep)"' : ''}>${b.state === 'sel' ? 'top-k 入选' : b.state === 'cur' ? '当前块' : b.state === 'fut' ? '不进候选' : '落选'}</text>`);
    if (b.state === 'sel' || b.state === 'cur') body.push(edge([81, 84], [x + 36, 100], { pulse: true, dur: 1.6, delay: 0.2 + k * 0.15, uid: UID, eid: `r${k}` }));
  });
  body.push(cap(36, 182, '朱砂 = top-k 选中（示意分数）；绿 = query 当前所在块恒入选，不经过打分器、不占 top-k 名额；灰蓝 = 含未来位置，不进候选', { size: 9.5 }));

  body.push(gradCard(UID, 'sel', 36, 198, 648, 56, '#cf9d92', 9));
  body.push(cap(52, 220, '选中块内全部原始 K/V 拼接 → 一段变长 dense attention（式 16）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 240, '块是连续内存：FlashAttention 的 varlen 接口直接承接——动态选择与 4.1 的精确 kernel 正交叠加', { size: 9.5 }));

  body.push(sumBar(36, 272, 648, '代入刻度：块长 64、取 top-4 → 每 query 实际读 256 个历史位置加当前块，打分只付块数次内积', 26, 10));
  body.push(cap(36, 316, 'SWA+MoBA hybrid（论文给出的部署形态）：近处滑窗恒可见、远处走块路由——近处召回不依赖打分器质量，做成结构保证', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 330, 648, '上限在打分器：零参数均值内积只表达「块均值方向与 query 对齐」；块内分辨率免费，块间分辨率就是打分器的上限', 26, 9.5));
  return scene(720, 370, body, { label: 'MoBA 块路由：query 对块均值向量打分取 top-4，当前块恒选、未来块屏蔽，选中块原始 K/V 拼成变长 dense attention；块长 64 时每 query 读 256 位置' }).svg();
}

/* ============================================================
 * 4.2 §8（afterHeading）— 质量风险：三类失败模式与各家保底
 * 可见集外驱逐（静态硬边界）/ 打分器漏选（动态上限）/ 保底结构对照。
 * ============================================================ */
function recallRisk() {
  const UID = 'p4rr';
  const body = [gradDefs(UID, [['hard', '#f8ebe6', '#f1d8cf'], ['soft', '#f5efe2', '#ece1cb'], ['net', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '稀疏方案的软肋是召回：三类失败模式各有各的机制，评估一个方案先看它覆盖哪一类', { size: 12, color: 'var(--ink-soft)' }));

  const rows = [
    { g: 'hard', stroke: '#cf9d92', y: 46, t: '① 可见集外驱逐（静态方案的硬边界）', s: '目标距 query 超过 L(w−1) 时计算图里根本没有边（式 3）——任何打分、任何训练都救不回', s2: 'sink 缺失是特例但机制不同：不是检索失败，是归一化压力失去出口后的整行权重重分配（§4）' },
    { g: 'soft', stroke: '#cbb98d', y: 132, t: '② 打分器漏选（动态方案的上限）', s: 'needle 所在位置排不进 top-K，效果等同于被驱逐——动态方案的召回率上限 = 打分器的召回率', s2: 'DSA 用 KL 蒸馏灌主模型行为（式 14）、NSA 复用压缩支路真实权重（式 9）都在抬这个上限；MoBA 零参数最便宜、上限也最依赖假设' },
    { g: 'net', stroke: '#a9bfa9', y: 218, t: '③ 各家的保底结构', s: 'NSA：compression 全局稀释在场 + sliding 近处硬保证；MoBA：当前块恒选 + SWA hybrid', s2: 'Gemma 3：每 6 层一次感受野重置；StreamingLLM：显式 sink 位——每家都给「窗口不够 / 打分失败」留了后手' },
  ];
  rows.forEach((r) => {
    body.push(gradCard(UID, r.g, 36, r.y, 648, 76, r.stroke, 9));
    body.push(`<text class="dia-title" x="52" y="${r.y + 22}" font-size="12">${r.t}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${r.y + 42}" font-size="9.5">${r.s}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${r.y + 60}" font-size="9.5">${r.s2}</text>`);
  });

  body.push(sealCallout(36, 308, 648, '评测警告：单针 needle 易饱和（学会「找异常 token」即满分），区分不了「可见集够大」与「真会检索」——多针 / 键值追踪见 4.6 RULER', 26, 9.5));
  body.push(cap(36, 352, '部署侧的风险形状：打分器在训练分布内召回率高，分布外（新文体、新语言、工具产出的格式化文本）可能静默退化——答案悄悄变差，不像显存溢出那样有声', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 370, '对应做法：保留 dense 对照探针集、周期性复测召回（deployment 议题）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 386, body, { label: '稀疏注意力三类失败模式：可见集外驱逐的硬边界、打分器漏选的上限、各家保底结构对照；单针 needle 易饱和与分布外静默退化' }).svg();
}

/* ============================================================
 * 4.3 §1（afterHeading）— 结合律重排：同一乘积，两种结合顺序
 * 左序 2T²(d_r+d_v)（causal 减半）vs 右序 4Td_rd_v；d_r=d_v=d 时比值 T/(2d)，
 * 交叉点 T = 2d；d=128：T=8192 省 32 倍、T=131072 省 512 倍。
 * ============================================================ */
function assocReorder() {
  const UID = 'p4ar';
  const body = [gradDefs(UID, [['left', '#f8ebe6', '#f1d8cf'], ['right', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, '换掉 softmax 核之后，乘法结合律就能换顺序：先算核矩阵还是先算状态，FLOPs 差一个 T/(2d)', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'O = (Φ(Q)Φ(K)ᵀ) V = Φ(Q) (Φ(K)ᵀV)（式 4）—— 左右数学相等，FLOPs 不等（1.2 的 2mnk 计数）', 26, 10));

  body.push(gradCard(UID, 'left', 36, 88, 316, 116, '#cf9d92', 9));
  body.push(cap(52, 110, '左序：先算 T×T 核矩阵', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 130, 'Φ(Q)Φ(K)ᵀ：[T,d_r]×[d_r,T] → 2T²d_r', { mono: true, size: 9.5 }));
  body.push(cap(52, 148, '(·)V：2T²d_v → 合计 2T²(d_r+d_v)', { mono: true, size: 9.5 }));
  body.push(cap(52, 168, 'causal 只需下三角，约减半；d_r=d_v=d 时 ≈ 2T²d', { size: 9.5 }));
  body.push(cap(52, 188, '最大对象 T×T —— 天然并行，也天然背 O(T²) 内存', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'right', 368, 88, 316, 116, '#a9bfa9', 9));
  body.push(cap(384, 110, '右序：先算 d_r×d_v 状态', { size: 11, weight: '650' }));
  body.push(cap(384, 130, 'Φ(K)ᵀV：[d_r,T]×[T,d_v] → 2Td_rd_v', { mono: true, size: 9.5 }));
  body.push(cap(384, 148, 'Φ(Q)(·)：2Td_rd_v → 合计 4Td_rd_v', { mono: true, size: 9.5 }));
  body.push(cap(384, 168, '前缀结构天然因果，没有浪费的半张矩阵', { size: 9.5 }));
  body.push(cap(384, 188, '最大对象 d_r×d_v —— 就是 §3 的 RNN 状态 S_t', { size: 9.5 }));

  body.push(cap(36, 230, '右序省多少倍（d = 128，比值 T/(2d)）——条长 ∝ 倍数：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 240, label: 'T = 8192', value: 32, max: 512, w: 330, grad: 'right', labelW: 110, suffix: '×' }));
  body.push(pbar(UID, { x: 36, y: 264, label: 'T = 131072', value: 512, max: 512, w: 330, grad: 'seal', delay: 0.25, labelW: 110, suffix: '×', hot: true }));
  body.push(cap(560, 251, '交叉点 T = 2d = 256：', { size: 9.5 }));
  body.push(cap(560, 267, '短于它左序更省，长于它右序赢', { size: 9.5 }));
  body.push(cap(560, 283, '序列越长，右序赢得越多', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 306, '两个代价注记：特征化本身要钱（Performer 型 φ 含一次 d_k×d_r 投影，逐 token 2d_kd_r，与右序主项同阶）；', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 324, '右序的训练形态不是把递推跑 T 步（串行灾难），而是 §8 的 chunkwise：块内并行、块间只传一份状态', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 340, body, { label: '结合律重排：左序先算 T×T 核矩阵 2T²d，右序先算状态 4Td²，d=128 时 T=8192 省 32 倍、T=131072 省 512 倍，交叉点 T=2d' }).svg();
}

/* ============================================================
 * 4.3 §4（afterHeading）— RetNet：固定衰减 γ 与半衰期
 * S_t = γS_{t−1} + v_t k_tᵀ；半衰期 ln2/ln(1/γ)：γ=0.99 约 69 步、γ=0.999 约 693 步。
 * ============================================================ */
function retnetDecay() {
  const UID = 'p4rn';
  const body = [gradDefs(UID, [['fast', '#f8ebe6', '#f1d8cf'], ['slow', '#ecf0f6', '#dfe6ef'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'RetNet 给状态乘一个固定衰减 γ：写入越久剩得越少，一层之内不同头配不同 γ，就有多个时间尺度', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'S_t = γ S_{t−1} + v_t k_tᵀ，o_t = S_t q_t（式 10）；核为 γ^{t−s}⟨q_t, k_s⟩（φ = 恒等、无 z_t 分母）', 26, 10));

  // 衰减曲线（两条 γ）
  const x0 = 70, y0 = 250, pw = 580, ph = 130, maxStep = 800;
  const X = (s) => x0 + (s / maxStep) * pw;
  const Y = (v) => y0 - v * ph;
  body.push(gradCard(UID, 'panel', 36, 86, 648, 200, '#cbb98d'));
  body.push(cap(52, 108, '写入之后还剩多少权重（γ^Δ，Δ = 经过的步数）', { size: 10 }));
  body.push(`<line class="dia-edge strong" x1="${x0}" y1="${y0}" x2="${x0 + pw}" y2="${y0}"/>`);
  body.push(`<line class="dia-edge strong" x1="${x0}" y1="${y0}" x2="${x0}" y2="${y0 - ph - 6}"/>`);
  body.push(arrowHead(x0 + pw, y0, 1, 0));
  body.push(arrowHead(x0, y0 - ph - 6, 0, -1));
  [0, 200, 400, 600, 800].forEach((s) => body.push(cap(X(s), y0 + 16, String(s), { mono: true, size: 8.5, anchor: 'middle' })));
  [0, 0.5, 1].forEach((v) => body.push(cap(x0 - 8, Y(v) + 4, v.toFixed(1), { mono: true, size: 8.5, anchor: 'end' })));
  body.push(cap(x0 + pw / 2, y0 + 32, '经过的步数 Δ', { size: 9, anchor: 'middle' }));
  const curve = (g) => {
    let pts = [];
    for (let s = 0; s <= maxStep; s += 8) pts.push(`${X(s).toFixed(1)},${Y(Math.pow(g, s)).toFixed(1)}`);
    return `<polyline points="${pts.join(' ')}" fill="none" stroke="${g === 0.99 ? 'var(--seal)' : '#7d94b5'}" stroke-width="2"/>`;
  };
  body.push(curve(0.999));
  body.push(curve(0.99));
  // 半衰期标记
  [[69, 0.99, 'var(--seal-deep)', 'γ = 0.99：半衰期约 69 步'], [693, 0.999, '#5f7794', 'γ = 0.999：半衰期约 693 步']].forEach(([s, g, c, lab], i) => {
    body.push(`<line class="dia-edge dash" x1="${X(s)}" y1="${Y(0.5)}" x2="${X(s)}" y2="${y0}"/>`);
    body.push(`<circle cx="${X(s)}" cy="${Y(0.5)}" r="3.4" fill="${c}"/>`);
    body.push(cap(X(s) + (i === 0 ? 8 : -8), Y(0.5) + (i === 0 ? -8 : 22), lab, { size: 9.5, anchor: i === 0 ? 'start' : 'end', color: c }));
  });
  body.push(`<line class="dia-edge dash" x1="${x0}" y1="${Y(0.5)}" x2="${x0 + pw}" y2="${Y(0.5)}"/>`);
  body.push(cap(x0 + pw - 4, Y(0.5) - 14, '剩一半', { size: 8.5, anchor: 'end' }));

  body.push(cap(36, 306, '半衰期 n₁ᐟ₂ = ln 2 / ln(1/γ)；近程头管局部句法、远程头管段落级依赖——γ 把「无限期平均累积」换成「指数遗忘窗口」', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 324, '状态范数有界（几何级数收敛），数值稳定性由此而来；尺度校准交给逐头 GroupNorm，而不是 z_t 分母', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 338, 648, '同一函数的三种算图仍在：parallel（式 9 掩码矩阵）· recurrent（式 10）· chunkwise（式 11，块间传状态、串行步数 T/C）', 26, 9.5));
  return scene(720, 378, body, { label: 'RetNet 衰减曲线：γ=0.99 半衰期约 69 步、γ=0.999 约 693 步，状态按指数遗忘窗口收缩，三种算图仍等价' }).svg();
}

/* ============================================================
 * 4.3 §5（afterHeading）— DeltaNet：一步在线 GD = 定点擦除 + 写入
 * S_t = S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ（式 13）；
 * β=1 精确写入、正交方向不动；残差 = 预测误差。
 * ============================================================ */
function deltaRule() {
  const UID = 'p4dr';
  const body = [gradDefs(UID, [['st', '#f5efe2', '#ece1cb'], ['erase', '#f8ebe6', '#f1d8cf'], ['write', '#ecf2ec', '#dfe9df'], ['out', '#ecf0f6', '#dfe6ef']])];
  body.push(cap(36, 28, '把状态当成一个正在在线学习的线性映射：每步让它拟合当前联想 k_t ↦ v_t，只走一步梯度下降', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'L_t(S) = ½‖Sk_t − v_t‖²，∇_S L_t = (Sk_t − v_t)k_tᵀ（式 12）→ 一步 GD、步长 β_t', 26, 10));

  body.push(gradCard(UID, 'st', 36, 88, 130, 62, '#cbb98d', 9));
  body.push(`<text class="dia-title dia-mono" x="101" y="113" text-anchor="middle" font-size="12.5">S_{t−1}</text>`);
  body.push(`<text class="dia-sub" x="101" y="132" text-anchor="middle" font-size="9">旧状态</text>`);
  body.push(gradCard(UID, 'erase', 216, 88, 190, 62, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="311" y="113" text-anchor="middle" font-size="12">右乘 (I − β_t k_t k_tᵀ)</text>`);
  body.push(`<text class="dia-sub" x="311" y="132" text-anchor="middle" font-size="9" fill="var(--seal-deep)">定点擦除：只动 k_t 方向（rank-1 downdate）</text>`);
  body.push(gradCard(UID, 'write', 456, 88, 190, 62, '#a9bfa9', 9));
  body.push(`<text class="dia-title dia-mono" x="551" y="113" text-anchor="middle" font-size="12">加上 β_t v_t k_tᵀ</text>`);
  body.push(`<text class="dia-sub" x="551" y="132" text-anchor="middle" font-size="9">写入：只写预测错的部分（残差）</text>`);
  body.push(edge([166, 119], [216, 119], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'e' }));
  body.push(arrowHead(216, 119, 1, 0));
  body.push(edge([406, 119], [456, 119], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'w' }));
  body.push(arrowHead(456, 119, 1, 0));
  body.push(gradCard(UID, 'out', 250, 176, 180, 48, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="340" y="196" text-anchor="middle" font-size="12.5">S_t（式 13）</text>`);
  body.push(`<text class="dia-sub" x="340" y="214" text-anchor="middle" font-size="9">擦除作用于旧状态，写入在其后相加</text>`);
  body.push(edge([551, 150], [430, 190], { pulse: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'o' }));
  body.push(arrowHead(430, 190, -1, 0.3));

  const props = [
    ['β_t = 1：一步精确写入', 'S_t k_t = S_{t−1}(k_t − k_t) + v_t = v_t｜当前联想写入即精确可读'],
    ['u ⊥ k_t：正交方向不动', '(I − βkkᵀ)u = u 且 kᵀu = 0 消去写入项｜⟹ S_t u = S_{t−1}u：擦除是定点的'],
  ];
  props.forEach(([t, s], i) => {
    const x = 36 + i * 332;
    body.push(gradCard(UID, i ? 'write' : 'erase', x, 244, 316, 62, i ? '#a9bfa9' : '#cf9d92', 9));
    body.push(`<text class="dia-title" x="${x + 14}" y="266" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 14}" y="284" font-size="9">${s.split('｜')[0]}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="298" font-size="9">${s.split('｜')[1]}</text>`);
  });
  body.push(cap(36, 328, '为什么只做一步、不做全量最小二乘：从头重解每步 O(t·d_k² + d_k³)、增量维护逆矩阵每步 O(d_k²)、一步在线 GD 只要 O(d_v·d_k)', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 342, 648, '更本质的差别在目标：全量解同等拟合所有历史对（干扰随 t 累积），一步 GD 只对当前对负责、旧对被渐进挤出——§10 的容量界由此显形', 26, 9.5));
  return scene(720, 382, body, { label: 'DeltaNet 一步在线 GD：旧状态右乘擦除矩阵再加写入项，β=1 时精确写入、正交方向不动；残差是预测误差，只写预测错的部分' }).svg();
}

/* ============================================================
 * 4.3 §6（afterHeading）— GDN 三个旋钮与 GDN-2 的解耦
 * S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ（式 14）；
 * 数值例 β=0.5、α=0.9：旧内容缩到 0.45 倍；GDN-2 把 β 拆成 b_t（key 侧）/ w_t（value 侧）。
 * ============================================================ */
function gdnGates() {
  const UID = 'p4gd';
  const body = [gradDefs(UID, [['a', '#f8ebe6', '#f1d8cf'], ['b', '#f5efe2', '#ece1cb'], ['c', '#ecf2ec', '#dfe9df'], ['two', '#ecf0f6', '#dfe6ef']])];
  body.push(cap(36, 28, 'GDN 在 DeltaNet 上补一个输入依赖的遗忘门：三个旋钮各管一件事，次序不能换', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'S_t = α_t · S_{t−1} · (I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ（式 14）；读出 o_t = S_t q_t', 26, 10.5));

  const knobs = [
    { g: 'a', stroke: '#cf9d92', x: 36, t: 'α_t：全局遗忘', s: '整个旧状态等比收缩', s2: 'RetNet γ 的输入依赖版' },
    { g: 'b', stroke: '#cbb98d', x: 256, t: '(I − β_t k_t k_tᵀ)：定点擦除', s: '只动 k_t 方向', s2: '§5 的 DeltaNet 项' },
    { g: 'c', stroke: '#a9bfa9', x: 476, t: 'β_t v_t k_tᵀ：写入', s: '当前联想写进状态', s2: '不被自己的擦除与遗忘衰减' },
  ];
  knobs.forEach((k, i) => {
    body.push(gradCard(UID, k.g, k.x, 88, 208, 84, k.stroke, 9));
    body.push(`<text class="dia-title" x="${k.x + 14}" y="110" font-size="11">${k.t}</text>`);
    body.push(`<text class="dia-sub" x="${k.x + 14}" y="130" font-size="9.5">${k.s}</text>`);
    body.push(`<text class="dia-sub" x="${k.x + 14}" y="148" font-size="9.5">${k.s2}</text>`);
    body.push(cap(k.x + 14, 164, `旋钮 ${i + 1}`, { size: 8.5 }));
  });
  body.push(cap(36, 192, '数值走一遍（‖k_t‖=1、β=0.5、α=0.9、读出方向 q_t=k_t）：旧内容沿 k_t 方向缩到 0.9×(1−0.5)=0.45 倍，新写入贡献 0.5·v_t', { size: 9.5 }));
  body.push(cap(36, 210, '退化链：α=1 回 DeltaNet；β=1、α=γ 是「RetNet + 定点覆写」。缺口：β=0 时写入同步归零，表达不了「关擦除、留写入」', { size: 9.5, color: 'var(--ink-faint)' }));

  // GDN-2 解耦
  body.push(gradCard(UID, 'two', 36, 226, 648, 96, '#aebcd2', 9));
  body.push(cap(52, 248, 'GDN-2：同一个 β 的双重身份拆成两个逐通道门（式 15）', { size: 11, weight: '650' }));
  body.push(cap(52, 268, 'b_t ∈ [0,1]^{d_k}：擦除门（key 侧逐通道，决定旧读出的哪些坐标被移除）', { size: 9.5 }));
  body.push(cap(52, 286, 'w_t ∈ [0,1]^{d_v}：写入门（value 侧逐通道，决定新 value 的哪些坐标被提交）；写入方向的 k_t 保持不动', { size: 9.5 }));
  body.push(cap(52, 306, '回退链逐档可验：b=w=β·1 → KDA 式 (16)；α=α·1 → GDN 式 (14)；b=0、w=1、α=γ·1 → 精确 RetNet 式 (10)', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 344, '遗忘与擦除正交：一个管「多久以前的内容整体淡出」，一个管「这个 key 方向的内容精确替换」；两个门都由当前输入算出（Gated 的所指）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 358, 648, '门控形式没有 z_t 分母：‖k‖=1、β∈(0,1) 时擦除矩阵特征值落在 (0,1]，α<1 再收缩一重——状态范数有界，尺度交给输出侧归一化', 26, 9.5));
  return scene(720, 398, body, { label: 'GDN 三个旋钮：α 全局遗忘、定点擦除、写入，数值例旧内容缩到 0.45 倍；GDN-2 把 β 拆成 key 侧擦除门 b 与 value 侧写入门 w，回退链到 KDA、GDN、RetNet' }).svg();
}

/* ============================================================
 * 4.3 §9（afterHeading）— Mamba/S6：ZOH 离散化 + selectivity
 * h' = Ah + Bx → Ā = e^{ΔA}、B̄ ≈ ΔB（式 19）；Δ_t/B_t/C_t 输入化（式 20）；
 * Δ 大 = 关注当前、Δ 小 = 状态冻结；时变 ⟹ 卷积核不存在 ⟹ 并行 scan。
 * ============================================================ */
function zohSelectivity() {
  const UID = 'p4mb2';
  const body = [gradDefs(UID, [['cont', '#ecf0f6', '#dfe6ef'], ['disc', '#f5efe2', '#ece1cb'], ['gate', '#f8ebe6', '#f1d8cf']])];
  body.push(cap(36, 28, 'SSM 从连续动力学出发：离散化之后，步长 Δ 变成一个逐时刻、逐通道的读写门', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'cont', 36, 46, 200, 76, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="136" y="70" text-anchor="middle" font-size="11.5">h'(t) = Ah(t) + Bx(t)</text>`);
  body.push(`<text class="dia-sub" x="136" y="90" text-anchor="middle" font-size="9">连续系统（式 18）</text>`);
  body.push(`<text class="dia-sub" x="136" y="106" text-anchor="middle" font-size="9">A 对角（S4D 谱系）</text>`);
  body.push(gradCard(UID, 'disc', 286, 46, 200, 76, '#cbb98d', 9));
  body.push(`<text class="dia-title dia-mono" x="386" y="70" text-anchor="middle" font-size="11.5">Ā = e^{ΔA}，B̄ ≈ ΔB</text>`);
  body.push(`<text class="dia-sub" x="386" y="90" text-anchor="middle" font-size="9">零阶保持 ZOH（式 19）</text>`);
  body.push(`<text class="dia-sub" x="386" y="106" text-anchor="middle" font-size="9">区间内 x 恒定，对角 A 下逐元素 exp</text>`);
  body.push(gradCard(UID, 'gate', 536, 46, 148, 76, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="610" y="70" text-anchor="middle" font-size="11">Δ_t, B_t, C_t</text>`);
  body.push(`<text class="dia-sub" x="610" y="90" text-anchor="middle" font-size="9">全部由输入算出</text>`);
  body.push(`<text class="dia-sub" x="610" y="106" text-anchor="middle" font-size="9">selectivity（式 20）</text>`);
  body.push(edge([236, 84], [286, 84], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'd' }));
  body.push(arrowHead(286, 84, 1, 0));
  body.push(edge([486, 84], [536, 84], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 's' }));
  body.push(arrowHead(536, 84, 1, 0));

  // Δ 的两个极端
  body.push(cap(36, 150, 'Δ_t 的角色（ā_{t,i} = e^{Δ_{t,i} a_i} 随 Δ 单调降）：', { size: 10 }));
  body.push(gradCard(UID, 'gate', 36, 162, 316, 76, '#cf9d92', 9));
  body.push(cap(52, 184, 'Δ 大：旧状态快衰减、新输入权重大', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 204, '= 关注当前 token，把旧的忘掉', { size: 9.5 }));
  body.push(cap(52, 224, '半衰期 n₁ᐟ₂ = ln 2 / (Δ_t |a_i|) 变短', { size: 9.5 }));
  body.push(gradCard(UID, 'disc', 368, 162, 316, 76, '#cbb98d', 9));
  body.push(cap(384, 184, 'Δ 小：状态近似冻结', { size: 10.5, weight: '650' }));
  body.push(cap(384, 204, '= 忽略当前输入，把旧的留住', { size: 9.5 }));
  body.push(cap(384, 224, '与 §6-7 的 (α_t, β_t) 是同一族读写门', { size: 9.5 }));

  body.push(sumBar(36, 256, 648, '后果链：参数输入化 ⟹ 时变系统 ⟹ 卷积核不存在 ⟹ 训练走并行 scan（总功 O(TN)，深度压到 O(log T)）', 26, 10));
  body.push(cap(36, 300, 'S4 一代 (Δ,A,B,C) 全序列共享（LTI）：整序列等价一个卷积核，FFT 并行训练；天花板是对所有输入同一动力学，不能按内容决定记什么', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 318, '与 §8 对照：同一类递推的两种并行化——scan 在时间维上做结合律树，chunkwise 按块做矩阵化；Mamba-2 的 SSD 把两座桥搭死（半可分矩阵）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 334, body, { label: 'Mamba S6：连续系统经 ZOH 离散化为 Ā=e^{ΔA}、B̄≈ΔB，Δ B C 全部输入化；Δ 大关注当前、Δ 小状态冻结，时变导致卷积核不存在改走并行 scan' }).svg();
}

/* ============================================================
 * 4.3 §10（afterHeading）— 固定状态的精确回忆上界
 * 单头精确联想 ≤ d_k 对；d_k=128、n=1024 时 SNR ≈ 0.125（−9 dB）；
 * KV cache 无此界但内存随 n 涨；hybrid 分层绕开。
 * ============================================================ */
function recallBound() {
  const UID = 'p4rb';
  const body = [gradDefs(UID, [['state', '#f5efe2', '#ece1cb'], ['cache', '#ecf0f6', '#dfe6ef'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '定长状态把任意长前缀压进 d_v×d_k 个定数——省内存的根源，也是精确回忆上界的根源', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'state', 36, 46, 316, 130, '#cbb98d', 9));
  body.push(cap(52, 68, 'linear state：充分统计量极端', { size: 11, weight: '650' }));
  // 128 个槽位示意（8×16 格）
  for (let r = 0; r < 4; r++) for (let c = 0; c < 16; c++) {
    const k = r * 16 + c;
    body.push(`<rect class="${k < 40 ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${k < 40 ? `style="--i:${(0.2 + k * 0.02).toFixed(2)}"` : ''} x="${52 + c * 17}" y="${80 + r * 17}" width="14" height="14" rx="3"/>`);
  }
  body.push(cap(52, 158, 'd_k = 128 个独立方向 = 128 对联想预算（示意画 64 格）', { size: 9 }));
  body.push(cap(52, 170, '朱砂 = 已被联想占用的方向；第 10⁶ 步与第 1 步竞争同一份状态', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cache', 368, 46, 316, 130, '#aebcd2', 9));
  body.push(cap(384, 68, 'KV cache：数据库极端', { size: 11, weight: '650' }));
  for (let k = 0; k < 16; k++) {
    body.push(`<rect class="dia-mx-on sig-cell" style="--i:${(0.2 + k * 0.05).toFixed(2)}" x="${384 + k * 17}" y="80" width="14" height="58" rx="3"/>`);
  }
  body.push(cap(384, 156, '每对 (k_s, v_s) 原样驻留：查询零失真', { size: 9 }));
  body.push(cap(384, 168, '代价：内存随 n 线性涨（2.4 式 9）', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sumBar(36, 194, 648, '命题：对任意 v_1..v_n 存在 S 使 Sk_i = v_i ⟺ {k_i} 线性无关 ⟹ 单头精确联想 ≤ d_k 对；头间不互济', 26, 10));
  body.push(cap(36, 240, '近似版（加性状态的干扰）：单位球面随机键，信噪比 ≈ d_k/(n−1)——条长 ∝ SNR：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 250, label: 'n = 128', value: 1.0, max: 1, w: 300, grad: 'ok', labelW: 110, suffix: '（0 dB 附近）' }));
  body.push(pbar(UID, { x: 36, y: 274, label: 'n = 1024', value: 0.125, max: 1, w: 300, grad: 'seal', delay: 0.25, labelW: 110, suffix: '（约 −9 dB）', hot: true }));
  body.push(cap(560, 261, '可靠读出要求 n = O(d_k)，', { size: 9.5 }));
  body.push(cap(560, 277, '与 rank 界同刻度', { size: 9.5 }));

  body.push(cap(36, 316, '三件工具各削一种干扰：擦除（§5）削同方向残留、遗忘（§6-7）削远期累积、衰减另加有效窗口 ~1/(1−γ)——都在与这条界周旋，都不能取消它', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 330, 648, '界约束的是「任意值的精确回忆」；语言建模的长程统计多为低秩可压缩结构，PPL 逼近 full attention 与这条界不冲突——冲突在逐位复制与精确检索', 26, 9.5));
  body.push(cap(36, 374, '工程回答是 hybrid：少数 full 层保精确检索、linear 层扛吞吐与定长状态（4.4）——边界没有被打破，是被分层绕开', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 390, body, { label: '固定状态回忆上界：d_k=128 个独立方向即 128 对联想预算，n=1024 时信噪比跌到 0.125；KV cache 无此界但内存随 n 涨，hybrid 分层绕开' }).svg();
}

/* ============================================================
 * 4.4 §4（afterHeading）— Kimi Linear：full 层为什么敢用 NoPE
 * 27 层 = 20 KDA + 7 MLA-NoPE（full 在 4,8,…,24,27）；
 * 论证一：KDA 递推对顺序非交换，位置已写进 stream；论证二：NoPE 拆掉 RoPE×低秩冲突。
 * cache −75% = 7/27 层数比；1M decode 6.3×（Fig 1(b)）。
 * ============================================================ */
function kimiNope() {
  const UID = 'p4kn';
  const body = [gradDefs(UID, [['kda', '#f0f0f4', '#e4e4ec'], ['full', '#f9eeea', '#f1d8cf'], ['arg', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'Kimi Linear：27 层 = 20 KDA + 7 full attention，full 层用 MLA 但把 RoPE 关掉（mla_use_nope = true）', { size: 12, color: 'var(--ink-soft)' }));

  // 层条（27 层，full 在 4,8,12,16,20,24,27）
  const fullSet = new Set([4, 8, 12, 16, 20, 24, 27]);
  for (let l = 1; l <= 27; l++) {
    const x = 36 + (l - 1) * 24;
    const isF = fullSet.has(l);
    body.push(`<rect class="sig-cell" style="--i:${(l * 0.06).toFixed(2)}" x="${x}" y="46" width="20" height="34" rx="4" fill="${isF ? 'url(#' + UID + '-full)' : 'url(#' + UID + '-kda)'}" stroke="${isF ? '#cf9d92' : '#b6b6c4'}" stroke-width="1"/>`);
    if (isF) body.push(cap(x + 10, 94, String(l), { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  }
  body.push(cap(36, 112, '朱砂 = full 层（MLA + NoPE）；灰 = KDA 层。前 24 层严格 3:1，第 27 层额外加一个 full——输出端最后一道精确检索保险', { size: 9.5 }));

  body.push(gradCard(UID, 'arg', 36, 128, 316, 116, '#cbb98d', 9));
  body.push(cap(52, 150, '为什么可行：位置对称性已经不在了', { size: 11, weight: '650' }));
  body.push(cap(52, 170, 'KDA 递推对输入顺序非交换：时序连乘 + 秩一写入，', { size: 9.5 }));
  body.push(cap(52, 186, '置换输入必然改变状态与读出（练习 2）', { size: 9.5 }));
  body.push(cap(52, 206, '顺序信息以「学出来的时间尺度」写进 stream 特征；', { size: 9.5 }));
  body.push(cap(52, 222, 'full 层只需按内容检索，顺序由 linear 层兜底', { size: 9.5 }));
  body.push(cap(52, 238, '等距 3:1 还保证顺序信号的传输距离有界', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'arg', 368, 128, 316, 116, '#cbb98d', 9));
  body.push(cap(384, 150, '为什么想要：拆掉 RoPE×低秩冲突', { size: 11, weight: '650' }));
  body.push(cap(384, 170, '无旋转则 R_{n−t} 不再卡在 W^UK 与 c 之间，', { size: 9.5 }));
  body.push(cap(384, 186, '朴素低秩吸收畅通（4.1 §4.1 的冲突消失）', { size: 9.5 }));
  body.push(cap(384, 206, 'cache 保持 576 元素 / token / 层，decode 直接对', { size: 9.5 }));
  body.push(cap(384, 222, 'latent 打分，两侧吸收无需 decoupled 通道配合', { size: 9.5 }));
  body.push(cap(384, 238, 'RoPE 在这里是花钱买 KDA 已免费提供的信号', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 268, '论文数字（两档训练量勿混：公平对照 1.4T tokens，发布 checkpoint 5.7T）——条长 ∝ 比例：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 278, label: 'cache 斜率', value: 25.9, max: 100, w: 380, grad: 'seal', labelW: 110, suffix: '%（−75% = 7/27 层数比）', hot: true }));
  body.push(pbar(UID, { x: 36, y: 302, label: 'decode 吞吐', value: 6.3, max: 6.3, w: 380, grad: 'full', delay: 0.25, labelW: 110, suffix: '×（1M 上下文，Fig 1(b)）' }));
  body.push(cap(36, 336, '摘要写 up to 6×、精确值 6.3×；「公平对照下全面超过 full attention」是在 3:1 hybrid 形态下达成的，不是纯 KDA（§8）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 352, body, { label: 'Kimi Linear 27 层布局：20 KDA 加 7 个 MLA-NoPE full 层（末层例外）；NoPE 双重论证（KDA 已破位置对称、拆 RoPE 低秩冲突），cache 斜率剩 25.9%、decode 6.3 倍' }).svg();
}

/* ============================================================
 * 4.4 §8（afterHeading）— 设计空间三旋钮 + 层型二维网格
 * 比例 r（3:1 vs 7:1）/ 位置（等距 vs 末层例外）/ 门控（标量 vs 对角；输出门；partial RoPE vs NoPE）。
 * ============================================================ */
function designSpace() {
  const UID = 'p4ds';
  const body = [gradDefs(UID, [['k1', '#f8ebe6', '#f1d8cf'], ['k2', '#f5efe2', '#ece1cb'], ['k3', '#ecf0f6', '#dfe6ef'], ['grid', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'hybrid 的设计空间：三个正交旋钮，外加一张远未填满的层型网格', { size: 12, color: 'var(--ink-soft)' }));

  const knobs = [
    { g: 'k1', stroke: '#cf9d92', x: 36, t: '① 比例 r', s: '3:1（Qwen3-Next、Kimi 名义）', s2: 'vs 7:1（MiniMax-01、Jamba）', s3: '检索密度 ↔ 内存斜率的直接交换', s4: '公开坐标里尚无系统的 r 扫描' },
    { g: 'k2', stroke: '#cbb98d', x: 256, t: '② 位置', s: '等距周期（interval=4、每第 8 层）', s2: 'vs 周期 + 末层例外（Kimi 第 27 层）', s3: '端点加固是多家共识性手感', s4: '「集中还是铺开」没有论文级对照' },
    { g: 'k3', stroke: '#aebcd2', x: 476, t: '③ 门控方式', s: 'linear 侧：GDN 标量门 vs KDA 对角门', s2: 'full 侧：sigmoid 输出门 vs 无门 MLA', s3: '位置编码：partial RoPE（0.25/0.5）', s4: 'vs NoPE（§4 论证）' },
  ];
  knobs.forEach((k) => {
    body.push(gradCard(UID, k.g, k.x, 46, 208, 122, k.stroke, 9));
    body.push(`<text class="dia-title" x="${k.x + 14}" y="68" font-size="12">${k.t}</text>`);
    [k.s, k.s2, k.s3, k.s4].forEach((t, i) => body.push(cap(k.x + 14, 90 + i * 18, t, { size: 9 })));
  });

  // 层型二维网格
  body.push(gradCard(UID, 'grid', 36, 186, 648, 140, '#cbb98d', 9));
  body.push(cap(52, 208, '层型选择：linear 侧四档 × full 侧三档——已落格四家互不重合', { size: 10.5, weight: '650' }));
  const lin = ['S6 / Mamba', 'RetNet 固定衰减', 'GDN 标量门', 'KDA 对角门'];
  const full = ['MHA', 'GQA', 'MLA'];
  lin.forEach((t, i) => body.push(cap(160, 245 + i * 22, t, { size: 9, anchor: 'end' })));
  full.forEach((t, j) => body.push(cap(220 + j * 110, 224, t, { mono: true, size: 9.5, anchor: 'middle' })));
  for (let i = 0; i < 4; i++) for (let j = 0; j < 3; j++) {
    body.push(`<rect class="dia-mx-off" x="${170 + j * 110}" y="${232 + i * 22}" width="100" height="18" rx="3"/>`);
  }
  body.push(`<rect class="dia-mx-hot" x="${170 + 2 * 110}" y="${232 + 3 * 22}" width="100" height="18" rx="3"/>`);
  body.push(cap(220 + 2 * 110, 245 + 3 * 22, 'Kimi Linear', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-mx-hot" x="${170 + 1 * 110}" y="${232 + 2 * 22}" width="100" height="18" rx="3"/>`);
  body.push(cap(220 + 1 * 110, 245 + 2 * 22, 'Qwen3-Next', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-mx-hot" x="${170 + 1 * 110}" y="232" width="100" height="18" rx="3"/>`);
  body.push(cap(220 + 1 * 110, 245, 'Jamba', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-mx-hot" x="${170 + 1 * 110}" y="${232 + 1 * 22}" width="100" height="18" rx="3"/>`);
  body.push(cap(220 + 1 * 110, 245 + 1 * 22, 'MiniMax', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(500, 240, '填格子的依据应当来自 §7 的数字', { size: 9.5 }));
  body.push(cap(500, 258, '与 §8 前半的边界，而不是谱系惯性', { size: 9.5 }));
  body.push(cap(500, 282, '弱项任务族：精确复制与多 key 精确检索', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(500, 300, '强项：长上下文 PPL 与吞吐 / 内存', { size: 9.5 }));

  body.push(sealCallout(36, 342, 648, '强弱边界不是「hybrid 能不能检索」，而是「r 能推到多大」：7:1 把检索职责压到 10 层，跨模型检索质量的统一横评尚缺', 26, 9.5));
  return scene(720, 382, body, { label: 'hybrid 设计空间三旋钮：比例 r、full 层位置、门控方式；linear 四档乘 full 三档的层型网格上已落格四家互不重合（Kimi K3 未落格），网格远未填满' }).svg();
}

/* ============================================================
 * 4.5 §1（afterHeading）— MoE 解耦：容量按总参数、计算按激活
 * 参数 ×N_e、FLOPs ×(k+K_s)；ρ = (k+K_s)/N_e：25% → 6.25% → 3.5% → 2.1%。
 * ============================================================ */
function moeDecouple() {
  const UID = 'p4md';
  const body = [gradDefs(UID, [['dense', '#ecf0f6', '#dfe6ef'], ['moe', '#f5efe2', '#ece1cb'], ['hot', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'MoE 把 FFN 复制成 N_e 份，每个 token 只激活 k 份：参数与计算就此解耦', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'dense', 36, 46, 200, 116, '#aebcd2', 9));
  body.push(cap(52, 68, 'dense FFN', { size: 11, weight: '650' }));
  body.push(chip(52, 80, 168, 40, '一份 SwiGLU', { fill: 'var(--paper-raised)', stroke: '#aebcd2', size: 11 }));
  body.push(cap(52, 138, '参数 3·d·d_ff', { mono: true, size: 9.5 }));
  body.push(cap(52, 154, '每 token FLOPs 6·d·d_ff', { mono: true, size: 9.5 }));

  body.push(gradCard(UID, 'moe', 268, 46, 416, 116, '#cbb98d', 9));
  body.push(cap(284, 68, 'MoE 层：N_e 个 expert + 一台 router', { size: 11, weight: '650' }));
  for (let k = 0; k < 8; k++) {
    const on = k === 1 || k === 4;
    body.push(`<rect class="${on ? 'sig-cell' : ''}" style="${on ? '--i:0.3' : ''}" x="${284 + k * 48}" y="80" width="42" height="40" rx="7" fill="${on ? 'url(#' + UID + '-hot)' : 'var(--paper-sunk)'}" stroke="${on ? 'var(--seal)' : 'var(--rule)'}" stroke-width="1"/>`);
    body.push(cap(305 + k * 48, 104, on ? '激活' : 'E' + (k + 1), { size: 8.5, anchor: 'middle', color: on ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  }
  body.push(cap(284, 138, '参数 ×N_e（容量）', { mono: true, size: 9.5 }));
  body.push(cap(480, 138, 'FLOPs 只 ×(k + K_s)（计算）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(284, 154, '示意 8 个 expert 里激活 2 个；K_s = 常驻共享 expert 数', { size: 9 }));

  body.push(sumBar(36, 180, 648, '激活比例 ρ = (k + K_s)/N_e 就是稀疏度；1.2 式 (9) 的 C ≈ 6·N_act·D 里出现的只有激活参数', 26, 10));
  body.push(cap(36, 226, '四家锚点的稀疏度（条长 ∝ ρ）：', { size: 10 }));
  const rows = [['Mixtral 8 选 2', 25, '46.7B / 12.9B'], ['Qwen3-30B 128 选 8', 6.25, '30.5B / 3.3B'], ['DeepSeek-V3 257 选 9', 3.5, '671B / 37B'], ['Qwen3-Next 513 选 11', 2.1, '80B / 3B [W]']];
  rows.forEach(([lab, v, note], i) => {
    body.push(pbar(UID, { x: 36, y: 236 + i * 24, label: lab, value: v, max: 25, w: 260, grad: i === 3 ? 'seal' : 'moe', delay: i * 0.15, labelW: 160, suffix: '%', hot: i >= 2 }));
    body.push(cap(500, 247 + i * 24, note, { mono: true, size: 9 }));
  });
  body.push(cap(36, 348, 'V3 实数：单 expert 3×7168×2048 ≈ 44.0M，单层 257×44.0 ≈ 11.3B，58 层 ≈ 656B；每 token 每层走 9 个 expert ≈ 396M 参数', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 362, 648, 'N_act 按延迟与吞吐定价，N_tot 按显存与互联定价——同参数的 dense FFN 每 token 要付 257/9 ≈ 28.6 倍 FLOPs', 26, 9.5));
  return scene(720, 402, body, { label: 'MoE 解耦：参数乘 N_e、FLOPs 只乘 k+K_s；四家稀疏度 25%、6.25%、3.5%、2.1% 按比例条对照，V3 单层 11.3B 而激活 396M' }).svg();
}

/* ============================================================
 * 4.5 §2.2（afterHeading）— aux loss：协方差分解与均值回复
 * L_aux = α N_e Σ f_i P_i（式 6）= α(1 + N_e² Cov)（式 8）；
 * 对角最小性 Σf² ≥ 1/N_e（式 9）；梯度 ∂L/∂p_i = αN_e f_i/T（式 10）。
 * ============================================================ */
function auxLoss() {
  const UID = 'p4al';
  const body = [gradDefs(UID, [['s1', '#f5efe2', '#ece1cb'], ['s2', '#ecf0f6', '#dfe6ef'], ['s3', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, '负载均衡辅助损失为什么起作用：不是「最小即均匀」，而是梯度把高负载者的概率往下压', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'L_aux = α · N_e · Σ_i f_i P_i（式 6）；f_i = 实际路由份额，P_i = router 平均概率（两者各自和为 1）', 26, 10));

  const steps = [
    { g: 's1', stroke: '#cbb98d', x: 36, t: '(i) 协方差分解（式 7/8）', s: '式 7：Σ f_i P_i = Cov + 1/N_e', s2: 'L_aux = α(1 + N_e²·Cov(f,P))', s3: '惩罚的是 f 与 P 的协同偏离｜单看一边平坦不算均衡' },
    { g: 's2', stroke: '#aebcd2', x: 256, t: '(ii) 对角最小性（式 9）', s: '硬化时 f = P：退化为 αN_e Σ f_i²', s2: 'Cauchy–Schwarz：Σ f_i² ≥ 1/N_e', s3: '等号当且仅当全等｜均匀是对角族唯一最小点' },
    { g: 's3', stroke: '#cf9d92', x: 476, t: '(iii) 梯度动力学（式 10）', s: 'f_i 是 top-k 指示：梯度几乎处处为 0', s2: '∂L/∂p_i(x_t) = αN_e f_i / T', s3: '高负载者被下压；softmax 归一｜把它转成相对抬升低负载者' },
  ];
  steps.forEach((s) => {
    body.push(gradCard(UID, s.g, s.x, 88, 208, 116, s.stroke, 9));
    body.push(`<text class="dia-title" x="${s.x + 14}" y="110" font-size="10.5">${s.t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${s.x + 14}" y="130" font-size="8.5">${s.s}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${s.x + 14}" y="148" font-size="8.5">${s.s2}</text>`);
    body.push(`<text class="dia-sub" x="${s.x + 14}" y="170" font-size="9">${s.s3.split('｜')[0]}</text>`);
    body.push(`<text class="dia-sub" x="${s.x + 14}" y="186" font-size="9">${s.s3.split('｜')[1]}</text>`);
  });

  // 均值回复示意：负载条被推回均匀
  body.push(cap(36, 230, '均值回复：任何偏离均匀的配置都产生把它推回去的力（示意条长 ∝ 负载份额）', { size: 10 }));
  const f = [0.45, 0.25, 0.18, 0.08, 0.04];
  f.forEach((v, i) => {
    const x = 60 + i * 120;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${x}" y="${290 - v * 100}" width="46" height="${v * 100}" rx="3" fill="${v > 0.2 ? 'url(#' + UID + '-seal)' : '#c9c4b8'}"/>`);
    body.push(cap(x + 23, 306, `f${i + 1}=${v}`, { mono: true, size: 8.5, anchor: 'middle' }));
    const top = 290 - v * 100;
    if (v > 0.2) { body.push(`<path class="dia-edge dash" d="M ${x + 23} 232 V ${top - 6}"/>`); body.push(arrowHead(x + 23, top - 6, 0, 1)); }
    if (v < 0.1) { body.push(`<path class="dia-edge dash" d="M ${x + 23} 296 V 276"/>`); body.push(arrowHead(x + 23, 276, 0, -1)); }
  });
  body.push(`<line class="dia-edge dash" x1="50" y1="270" x2="660" y2="270"/>`);
  body.push(cap(664, 274, '均匀 1/N_e', { size: 8.5, anchor: 'end' }));
  body.push(cap(36, 330, '内点不动点只有均匀分布；这正是 §3.2 aux-loss-free 偏置控制器能替代它的理由——同一个不动点，用控制回路而非损失实现', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 344, 648, '诚实边界：在整个 (f,P) 单纯形上双线性形的无约束最小点在反相关顶点（趋于 0），不在均匀点；可用是因为 f 与 P 由同一台 router 生成', 26, 9.5));
  return scene(720, 384, body, { label: 'aux loss 三步推导：协方差分解、对角最小性（Cauchy–Schwarz）、梯度只经 P 流动形成均值回复；负载条被推回均匀，诚实边界是全局最小不在均匀点' }).svg();
}

/* ============================================================
 * 4.5 §3.2（afterHeading）— DeepSeek-V3 路由：sigmoid + 偏置只进选择 + 组限定
 * s = σ(xᵀe)（式 16）；TopK(s+b, 8)、权重用无偏置 s 归一 ×2.5（式 17）；
 * b ← b + Δ(target−observed)（式 18，符号步 γ=1e-3）；256 expert 分 8 组选 4 组。
 * ============================================================ */
function v3Routing() {
  const UID = 'p4v3';
  const body = [gradDefs(UID, [['sig', '#ecf0f6', '#dfe6ef'], ['sel', '#f8ebe6', '#f1d8cf'], ['wt', '#ecf2ec', '#dfe9df'], ['grp', '#f5efe2', '#ece1cb']])];
  body.push(cap(36, 28, 'V3 路由三件套：sigmoid 亲和度、偏置只进选择不进权重、组限定分发', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'sig', 36, 46, 180, 62, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="126" y="70" text-anchor="middle" font-size="11.5">s_i = σ(x_tᵀ e_i)</text>`);
  body.push(`<text class="dia-sub" x="126" y="90" text-anchor="middle" font-size="9">式 16：各 expert 分数相互独立</text>`);
  body.push(gradCard(UID, 'sel', 266, 46, 200, 62, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="366" y="70" text-anchor="middle" font-size="11.5">TopK(s + b, k=8)</text>`);
  body.push(`<text class="dia-sub" x="366" y="90" text-anchor="middle" font-size="9" fill="var(--seal-deep)">式 17：偏置只进选择</text>`);
  body.push(gradCard(UID, 'wt', 516, 46, 168, 62, '#a9bfa9', 9));
  body.push(`<text class="dia-title dia-mono" x="600" y="70" text-anchor="middle" font-size="11">g = s/Σs × 2.5</text>`);
  body.push(`<text class="dia-sub" x="600" y="90" text-anchor="middle" font-size="9">权重用无偏置分数归一</text>`);
  body.push(edge([216, 77], [266, 77], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(266, 77, 1, 0));
  body.push(edge([466, 77], [516, 77], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(516, 77, 1, 0));
  // 偏置控制器回路
  const loop = 'M 366 108 C 366 140, 250 146, 200 132';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(easePulse(loop, 0.8, 2.0));
  body.push(cap(210, 152, 'b ← b + Δ(target − observed)（式 18）', { mono: true, size: 9.5 }));
  body.push(cap(210, 168, '符号步：过载减 γ、欠载加 γ，γ = 10⁻³；b 不在计算图里、无梯度路径', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 182, '归一化推迟到 top-k 之后、只在选中集合内进行（V2 用 softmax，V3 论文明文改 sigmoid）', { size: 9.5, color: 'var(--ink-faint)' }));

  // 组限定分发
  body.push(gradCard(UID, 'grp', 36, 194, 648, 106, '#cbb98d', 9));
  body.push(cap(52, 216, 'node-limited routing：256 个 expert 分 8 组，每 token 的分发目标节点数 ≤ 4', { size: 10.5, weight: '650' }));
  for (let g = 0; g < 8; g++) {
    const x = 52 + g * 78;
    const sel = g === 1 || g === 3 || g === 4 || g === 6;
    body.push(`<rect class="${sel ? 'sig-cell' : ''}" style="${sel ? '--i:0.4' : ''}" x="${x}" y="228" width="68" height="34" rx="7" fill="${sel ? 'url(#' + UID + '-sel)' : 'var(--paper-sunk)'}" stroke="${sel ? 'var(--seal)' : 'var(--rule)'}" stroke-width="1"/>`);
    body.push(cap(x + 34, 249, `组 ${g + 1}`, { size: 9.5, anchor: 'middle', color: sel ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  }
  body.push(cap(52, 280, '第一步：按组内 top-2 亲和度之和选 top-4 组；第二步：在选中组内取 top-8（示意选中 4 组）', { size: 9.5 }));
  body.push(cap(52, 294, '收益不在模型侧，在 §7 的通信：all-to-all 的扇出从「全设备」压成有界子集', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 316, 648, '控制器保证 batch 级均衡，单条序列内仍可能极端集中——V3 补一个系数极小的序列级辅助损失，只保底、不主导', 26, 9.5));
  body.push(cap(36, 360, '与 aux loss 的不动点等价：同一个均衡点，前者用梯度实现、后者用前馈偏置实现；目标函数里只剩 LM 一项', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 376, body, { label: 'V3 路由：sigmoid 亲和度、加偏置选 top-8 但权重用无偏置分数、偏置符号步控制器无梯度路径；256 expert 分 8 组选 4 组把扇出压到 4 节点' }).svg();
}

/* ============================================================
 * 4.5 §6.2（afterHeading）— self-speculative：接受率与期望产出
 * α = Σ min(p,q) = 1 − D_TV（式 22）；E[tokens] = (1−α^{γ+1})/(1−α)（式 23）；
 * γ=1 → 1+α；V3 第二 token 接受率 85–90% → 1.85–1.9 token/前向，实测约 1.8× TPS。
 * ============================================================ */
function specAccept() {
  const UID = 'p4sa';
  const body = [gradDefs(UID, [['draft', '#f5efe2', '#ece1cb'], ['verify', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']])];
  body.push(cap(36, 28, 'MTP 模块推理时翻过来当草稿：先猜 t+2，主模型一次前向并行验证两个位置', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'draft', 36, 46, 200, 62, '#cbb98d', 9));
  body.push(`<text class="dia-title" x="136" y="70" text-anchor="middle" font-size="11.5">草稿分布 q（MTP 模块）</text>`);
  body.push(`<text class="dia-sub" x="136" y="90" text-anchor="middle" font-size="9">条件于 backbone 表示，先猜 t+2</text>`);
  body.push(gradCard(UID, 'verify', 286, 46, 200, 62, '#aebcd2', 9));
  body.push(`<text class="dia-title" x="386" y="70" text-anchor="middle" font-size="11.5">目标分布 p（主模型）</text>`);
  body.push(`<text class="dia-sub" x="386" y="90" text-anchor="middle" font-size="9">一次前向并行验证两个位置</text>`);
  body.push(gradCard(UID, 'ok', 536, 46, 148, 62, '#a9bfa9', 9));
  body.push(`<text class="dia-title" x="610" y="70" text-anchor="middle" font-size="11">接受 min(1, p/q)</text>`);
  body.push(`<text class="dia-sub" x="610" y="90" text-anchor="middle" font-size="9">拒绝则从 (p−q)₊ 重采</text>`);
  body.push(edge([236, 77], [286, 77], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(286, 77, 1, 0));
  body.push(edge([486, 77], [536, 77], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(536, 77, 1, 0));
  body.push(cap(36, 128, '该规则保证输出分布精确等于 p——无损加速（练习 4 证）', { size: 9.5, color: 'var(--ink-faint)' }));

  // 重叠 = α
  body.push(cap(36, 154, '接受率 = 两个分布的重叠面积（示意条长 ∝ 概率质量）：', { size: 10 }));
  const q = [0.30, 0.25, 0.20, 0.15, 0.10], p = [0.42, 0.24, 0.16, 0.11, 0.07];
  for (let i = 0; i < 5; i++) {
    const x = 60 + i * 120;
    body.push(`<rect x="${x}" y="${230 - q[i] * 160}" width="46" height="${q[i] * 160}" rx="3" fill="#c9c4b8"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.12).toFixed(2)}" x="${x}" y="${230 - Math.min(p[i], q[i]) * 160}" width="46" height="${Math.min(p[i], q[i]) * 160}" rx="3" fill="url(#${UID}-seal)"/>`);
    body.push(`<rect x="${x + 50}" y="${230 - p[i] * 160}" width="46" height="${p[i] * 160}" rx="3" fill="none" stroke="#aebcd2" stroke-width="1.4"/>`);
    body.push(cap(x + 48, 246, `x${i + 1}`, { mono: true, size: 8.5, anchor: 'middle' }));
  }
  body.push(cap(60, 264, '灰 = 草稿 q · 朱砂 = 重叠 min(p,q) · 蓝框 = 目标 p', { size: 9.5 }));
  body.push(sumBar(36, 276, 648, 'α = Σ_x min(p(x), q(x)) = 1 − D_TV(p, q)（式 22）——草稿越贴近目标，α 越高', 26, 10.5));

  body.push(cap(36, 322, '每步草稿 γ 个 token 时的期望产出（式 23）：E = (1−α^{γ+1})/(1−α)；D=1 即 γ=1 → E = 1 + α', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 332, label: '标准 AR', value: 1.0, max: 1.9, w: 200, tone: '#c9c4b8', labelW: 130, suffix: ' token/前向' }));
  body.push(pbar(UID, { x: 36, y: 356, label: 'V3（α 85–90%）', value: 1.9, max: 1.9, w: 200, grad: 'seal', delay: 0.25, labelW: 130, suffix: ' token/前向（1.85–1.9）', hot: true }));
  body.push(cap(560, 343, '实测端到端约 1.8× TPS', { size: 9, weight: '650' }));
  body.push(cap(560, 361, '差值来自草稿前向与验证开销', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 392, 'MTP 与主模型共享 embedding、输出头且条件于真实前缀——正是把 D_TV 压小的结构手段；系统侧问题归 inference 4.4 / 4.5 / 7.2', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 408, body, { label: 'self-speculative 接受率：草稿 q 与目标 p 的重叠面积即 α=1−D_TV，γ=1 时期望产出 1+α；V3 接受率 85–90% 得 1.85–1.9 token 每前向、实测约 1.8 倍 TPS' }).svg();
}

/* ============================================================
 * 4.6 §1（afterHeading）— 四堵墙：长度方向的四项独立开销
 * 墙一 2T²d（1M 单层 8.2e15、32 层 2.6e17、交叉点 6.1e4）；墙二 cache（122 / 65.4 / 7.5 GiB）；
 * 墙三 H ≤ ln T、Δ ≥ ln T + σ²/2（8K→1M 需 4.8 nat）；墙四 慢通道角度出训练域。
 * ============================================================ */
function fourWalls() {
  const UID = 'p4fw';
  const body = [gradDefs(UID, [['w1', '#f8ebe6', '#f1d8cf'], ['w2', '#f5efe2', '#ece1cb'], ['w3', '#ecf0f6', '#dfe6ef'], ['w4', '#f0f0f4', '#e4e4ec']])];
  body.push(cap(36, 28, '「支持 1M token」背后是四项互相独立的开销：任何一项不付清，claimed context 就只是 config 里的数字', { size: 12, color: 'var(--ink-soft)' }));

  const walls = [
    { g: 'w1', stroke: '#cf9d92', x: 36, y: 46, t: '墙一：attention FLOPs ∝ T²', n: '8.2×10¹⁵', ns: '1M 单层（2T²d，d=4096）', s: '32 层合计 ≈ 2.6×10¹⁷；线性部分 ≈ 1.6×10¹⁶', s2: '交叉点 T* = N/(dL) ≈ 6.1×10⁴（8B 形态）', s3: '单卡 10¹⁵ FLOPS 理想下界约 260 秒——首先是 prefill 延迟墙' },
    { g: 'w2', stroke: '#cbb98d', x: 368, y: 46, t: '墙二：KV cache ∝ T', n: '122 GiB', ns: 'GQA-8 在 1M（32 层）', s: 'MLA-61 层 ≈ 65.4 GiB；KDA hybrid ≈ 7.5 GiB + 20 MiB', s2: 'decode 每步读 122 GiB，3 TB/s 下界约 40 ms/token', s3: 'DSA 存量不变、每步只读 top-2048 行（约 0.2%）' },
    { g: 'w3', stroke: '#aebcd2', x: 36, y: 190, t: '墙三：softmax 熵稀释', n: 'Δ ≥ ln T', ns: '目标拿到半数 mass 的条件（式 5）', s: 'H(p) ≤ ln T，均匀摊开时每 key 保底份额 1/T', s2: '8K → 1M（s=128）凭空需要额外 ln 128 ≈ 4.8 nat', s3: '「score 排第一」≠「attention 给了足够份额」；sink 同源' },
    { g: 'w4', stroke: '#b6b6c4', x: 368, y: 190, t: '墙四：RoPE 角度出训练域', n: 'λ_j > W', ns: '慢通道窗内转不满一圈', s: '训练全程只见过角度区间 [0, Wθ_j]', s2: '推理越窗 → 进入未训区间 → PPL 在窗界断崖上升', s3: '对偶：压小位置会伤快通道的相邻分辨率（§1.4）' },
  ];
  walls.forEach((w) => {
    body.push(gradCard(UID, w.g, w.x, w.y, 316, 130, w.stroke, 9));
    body.push(`<text class="dia-title" x="${w.x + 14}" y="${w.y + 22}" font-size="11.5">${w.t}</text>`);
    body.push(`<text class="dia-mono" x="${w.x + 302}" y="${w.y + 22}" text-anchor="end" font-size="12" font-weight="650" fill="var(--seal-deep)">${w.n}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${w.x + 302}" y="${w.y + 38}" text-anchor="end" font-size="8.5">${w.ns}</text>`);
    [w.s, w.s2, w.s3].forEach((t, i) => body.push(cap(w.x + 14, w.y + 60 + i * 20, t, { size: 9 })));
  });

  body.push(sealCallout(36, 336, 648, '§2–§4 的每个方法都可以标注它付的是哪一堵：缩放族付墙四（温度顺带补墙三），架构手段动墙一墙二，训练配方补信号密度', 26, 9.5));
  body.push(cap(36, 380, '本章数值设定：墙一用 8B 档 dense 形态代入，墙二按各家 config 逐行注明锚点，目标窗取 1M；缩放族曲线固定在 DeepSeek-V3 的 YaRN 字段', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 396, body, { label: '长上下文四堵墙：attention FLOPs 平方增长（1M 单层 8.2e15）、KV cache 线性增长（GQA-8 122 GiB）、softmax 熵稀释（Δ≥ln T）、RoPE 慢通道角度出训练域' }).svg();
}

/* ============================================================
 * 4.6 §2.5（afterHeading）— dual-chunk attention：不动频率，重编号位置
 * key 编号 j mod S；query 三张表 intra / successive / inter（式 16–18）；
 * 编号上界常数 W−1 与 T 无关；塌缩块身份、保块内顺序。
 * ============================================================ */
function dualChunk() {
  const UID = 'p4dc';
  const body = [gradDefs(UID, [['c1', '#f5efe2', '#ece1cb'], ['c2', '#ecf0f6', '#dfe6ef'], ['c3', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'DCA 走正交的一维：RoPE 频率原样不动，改的是喂给它的位置编号——相对编号永不超出预训练窗 W', { size: 12, color: 'var(--ink-soft)' }));

  // key 侧：逐块循环编号
  body.push(gradCard(UID, 'panel', 36, 46, 648, 92, '#cbb98d', 9));
  body.push(cap(52, 68, 'key 侧：P_k[j] = j mod S（式 16）——块身份被抹掉，只保块内顺序', { size: 10.5, weight: '650' }));
  for (let c = 0; c < 3; c++) {
    for (let k = 0; k < 6; k++) {
      const x = 60 + c * 210 + k * 32;
      body.push(chip(x, 80, 28, 26, String(k), { fill: 'url(#' + UID + '-c' + (c + 1) + ')', stroke: ['#cbb98d', '#aebcd2', '#cf9d92'][c], size: 10 }));
    }
    body.push(cap(60 + c * 210 + 90, 122, `第 ${c} 块（S = 6 示意）`, { size: 8.5, anchor: 'middle' }));
  }
  body.push(cap(52, 132, '', { size: 8 }));

  // query 侧三张表
  const tabs = [
    { g: 'c1', stroke: '#cbb98d', x: 36, t: 'intra（同块）', f: 'P_q[i] = r_i', s: 'Δ = r_i − r_j = i − j：真距离' },
    { g: 'c2', stroke: '#aebcd2', x: 256, t: 'successive（相邻块）', f: 'r_i < w：S + r_i；否则 W−1', s: 'r_i < w 时 Δ = i − j 也是真距离' },
    { g: 'c3', stroke: '#cf9d92', x: 476, t: 'inter（隔两块以上）', f: 'P_q[i] = W − 1（常数）', s: 'Δ = (W−1) − r_j ∈ [W−S, W−1]' },
  ];
  tabs.forEach((t) => {
    body.push(gradCard(UID, t.g, t.x, 156, 208, 96, t.stroke, 9));
    body.push(`<text class="dia-title" x="${t.x + 14}" y="178" font-size="11">${t.t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${t.x + 14}" y="198" font-size="9">${t.f}</text>`);
    body.push(`<text class="dia-sub" x="${t.x + 14}" y="220" font-size="9">${t.s}</text>`);
    body.push(cap(t.x + 14, 240, '式 (17)/(18) 的三段', { size: 8.5 }));
  });

  body.push(sumBar(36, 270, 648, '编号上界是常数 W−1，与序列总长 T 无关 ⟹ 位置编号永不超出训练分布，T 可以任意大（免训练外推的机制核心）', 26, 10));
  body.push(cap(36, 314, '设计取向：块内顺序优先于块间顺序——远期上下文里「哪句跟哪句」比「第 37 块还是第 52 块」携带更多可用信号', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 328, 648, '代价：两个不同的远块在位置侧完全不可区分，远程区分只能靠内容 score 自己拉开——回到 §1.3 的 Δ 预算', 26, 9.5));
  body.push(cap(36, 372, 'Qwen2.5-1M 的组合：rope_theta 抬到 10⁷（base 路线）+ DCA 重编号 + YaRN 温度修正——三件工具各管频率轴、编号、熵漂移', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 388, body, { label: 'dual-chunk attention：key 编号逐块循环 j mod S，query 三张表 intra successive inter，相对编号上界恒为 W−1 与 T 无关；塌缩块身份保块内顺序' }).svg();
}

/* ============================================================
 * 4.6 §4（afterHeading）— 训练配方：分阶段扩窗 + 长文档上采样
 * Llama-3.1 六阶段 8K→128K、约 800B token；V3 两阶段 4096×40=163840、119K H800 GPU-hours。
 * ============================================================ */
function stagedExt() {
  const UID = 'p4se';
  const body = [gradDefs(UID, [['st', '#f5efe2', '#ece1cb'], ['up', '#ecf0f6', '#dfe6ef'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '位置编码修好后，权重还要在目标长度上见过数据：分阶段抬窗 + 长文档上采样', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'st', 36, 46, 648, 124, '#cbb98d', 9));
  body.push(cap(52, 68, 'staged extension：Llama-3.1 从 8K 出发，六个阶段扩到 128K（约 800B token 预算）', { size: 10.5, weight: '650' }));
  const stages = ['阶段1 · 8K', '阶段2', '阶段3', '阶段4', '阶段5', '阶段6 · 128K'];
  stages.forEach((t, i) => {
    const x = 60 + i * 104;
    body.push(gradCard(UID, 'st', x, 82, 84, 36, '#cbb98d', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 42}" y="105" text-anchor="middle" font-size="10">${t}</text>`);
    if (i > 0) body.push(edge([x - 20, 100], [x, 100], { pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `s${i}` }));
  });
  body.push(cap(52, 130, '中间阶段窗长几何递增（示意，公比 q）；端点 8K / 128K 按论文', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 146, '每阶段三步：抬窗（配 §2 缩放）→ 在长文档上采样后的混合数据上续训 → 双校验（长程 needle + 短上下文回归）', { size: 9.5 }));
  body.push(cap(52, 162, 'DeepSeek-V3：两阶段扩窗，YaRN 落点 4096×40 = 163840，扩窗训练占 119K H800 GPU-hours', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'up', 36, 180, 316, 96, '#aebcd2', 9));
  body.push(cap(52, 202, '长文档上采样', { size: 11, weight: '650' }));
  body.push(cap(52, 222, '预训练语料长度分布重尾：≥128K 的连续文档占比极小', { size: 9.5 }));
  body.push(cap(52, 240, '直接训长窗 → 长程位置的梯度信号稀薄', { size: 9.5 }));
  body.push(cap(52, 258, '做法：按长度桶重加权，提高长文档采样份额', { size: 9.5 }));
  body.push(gradCard(UID, 'ok', 368, 180, 316, 96, '#a9bfa9', 9));
  body.push(cap(384, 202, '阶段化买的是什么', { size: 11, weight: '650' }));
  body.push(cap(384, 222, '等 token 量下两者同阶，但阶段化更省（末阶段主导）', { size: 9.5 }));
  body.push(cap(384, 240, '真正买的是「逐段可校验」：每阶段末确认当前窗已吸收，', { size: 9.5 }));
  body.push(cap(384, 258, '失败回退的成本只有一个阶段', { size: 9.5 }));

  body.push(sealCallout(36, 294, 648, '上采样同时改变领域分布（长文档集中在书籍 / 代码 / 长报告）——配方要在长程信号密度与领域漂移之间权衡，精确配比属未公开细节', 26, 9.5));
  body.push(cap(36, 338, '浅阶段学内容与短程结构、深阶段只补长程适配：任务难度与序列长度同步爬坡；Qwen2.5-1M 是这条线的完整实例（§2.5）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 354, body, { label: '扩窗训练配方：Llama-3.1 六阶段 8K 到 128K 约 800B token，每阶段抬窗续训双校验；长文档上采样补长程梯度信号，阶段化买的是逐段可校验' }).svg();
}

/* ============================================================
 * 4.6 §5（afterHeading）— claimed 与 effective：needle 的局限与 RULER
 * needle 单针单跳易饱和；RULER 13 任务 4 类；claimed 是 config，effective 要行为测量。
 * ============================================================ */
function claimedEffective() {
  const UID = 'p4ce';
  const body = [gradDefs(UID, [['needle', '#ecf2ec', '#dfe9df'], ['ruler', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, '「上下文长度」有两个数字：claimed 是 config 允许的，effective 是行为测量出来的', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'needle', 36, 46, 316, 128, '#a9bfa9', 9));
  body.push(cap(52, 68, 'needle-in-a-haystack：最弱意义的长程能力', { size: 10.5, weight: '650' }));
  for (let r = 0; r < 4; r++) for (let c = 0; c < 10; c++) {
    body.push(`<rect class="dia-mx-on sig-cell" style="--i:${((r + c) * 0.04).toFixed(2)}" x="${52 + c * 28}" y="${76 + r * 18}" width="24" height="14" rx="3"/>`);
  }
  body.push(cap(52, 158, '全绿只排除最差失效：单针、单跳、答案与针近乎逐字对应', { size: 8.5 }));
  body.push(cap(52, 172, '一个检索头对反常插入句的 Δ 远超 ln T 阈值', { size: 8.5 }));

  body.push(gradCard(UID, 'ruler', 368, 46, 316, 128, '#cf9d92', 9));
  body.push(cap(384, 68, 'RULER：13 个合成任务分四类，各压一种 Δ 预算', { size: 10.5, weight: '650' }));
  const kinds = [['retrieval', '多针并存、多 key 干扰：直接测式 (5) 的余量'], ['multi-hop tracing', '变量追踪链：每跳付一次 Δ，一跳稀释则链断'], ['aggregation', '全窗分布式计数：mass 要同时覆盖大量位置'], ['QA', '真问题嵌入长干扰文本：测语义检索而非模板']];
  kinds.forEach(([t, s], i) => {
    body.push(`<text class="dia-mono" x="384" y="${90 + i * 22}" font-size="9" fill="var(--seal-deep)">${t}</text>`);
    body.push(cap(384, 102 + i * 22, s, { size: 8.5 }));
  });

  body.push(cap(36, 200, 'claimed 侧（config / 报告实测）——条长 ∝ log₁₀(token 数)，不是线性刻度：', { size: 10 }));
  const models = [['Llama-3.1-8B', 131072, '六阶段扩训 + rope_theta 5×10⁵'], ['DeepSeek-V3', 163840, 'YaRN ×40 on 4096'], ['Qwen3-Next-80B', 262144, 'GDN hybrid（官方称可扩 1010000）'], ['Qwen2.5-1M', 1010000, 'base 10⁷ + DCA + YaRN 温度'], ['Kimi-Linear-48B', 1048576, 'KDA hybrid 3:1'], ['MiniMax-Text-01', 10240000, 'lightning hybrid（训练 1M / 外推 4M）']];
  models.forEach(([n, v, note], i) => {
    const w = (Math.log10(v) / 7.01) * 280;
    const y = 210 + i * 22;
    body.push(cap(36, y + 11, n, { mono: true, size: 9, anchor: 'start' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.12).toFixed(2)}" x="180" y="${y}" width="${w.toFixed(1)}" height="14" rx="3" fill="${i >= 4 ? '#c4503f' : '#c9c4b8'}"/>`);
    body.push(cap(180 + w - 6, y + 11, String(v), { mono: true, size: 9, anchor: 'end', color: i >= 4 ? 'var(--paper-raised)' : 'var(--ink-soft)' }));
    body.push(cap(500, y + 11, note, { size: 8.5 }));
  });
  body.push(sealCallout(36, 350, 648, 'effective 侧只有行为测量能填：多数受测模型的 effective context 短于 claimed（RULER 定性结论）——四堵墙全部付清，两个数字才会重合', 26, 9.5));
  return scene(720, 390, body, { label: 'claimed 与 effective：needle 全绿只排除最差失效，RULER 四类任务各压一种 Δ 预算；六家 claimed 窗长按 log10 刻度条对照，effective 需行为测量' }).svg();
}

/* ============================================================
 * 4.7 §3（afterHeading）— superposition：n > d 的叠加几何
 * h = Wx、x̂ = ReLU(Wᵀh+b)；重建 = self + interference（式 4）；
 * 容量 n ~ exp(ε²d/4)；稀疏判据 nS ≪ d（式 5）。
 * ============================================================ */
function superposition() {
  const UID = 'p4sp';
  const body = [gradDefs(UID, [['geo', '#f5efe2', '#ece1cb'], ['int', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '要编码的特征数 n 远大于 stream 维数 d，而 d 维空间里的正交方向只有 d 个——模型只能近似正交地挤', { size: 12, color: 'var(--ink-soft)' }));

  // 左：方向扇（d 维里塞 n 个方向）
  body.push(gradCard(UID, 'geo', 36, 46, 316, 176, '#cbb98d', 9));
  body.push(cap(52, 68, 'd 维单位球上塞 n 个方向（n > d）', { size: 10.5, weight: '650' }));
  const cx = 190, cy = 140, R = 48;
  body.push(`<circle cx="${cx}" cy="${cy}" r="${R}" fill="none" stroke="var(--rule)" stroke-width="1"/>`);
  for (let k = 0; k < 14; k++) {
    const a = (-160 + k * 24) * Math.PI / 180;
    const hot = k === 5 || k === 6;
    body.push(`<line x1="${cx}" y1="${cy}" x2="${(cx + R * Math.cos(a)).toFixed(1)}" y2="${(cy + R * Math.sin(a)).toFixed(1)}" stroke="${hot ? 'var(--seal)' : '#a9a498'}" stroke-width="${hot ? 2 : 1.1}"/>`);
  }
  body.push(cap(52, 200, '朱砂两条夹角很小：内积 ≈ 干扰（随机方向内积 ~ N(0, 1/d)）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 214, '最大成对内积按 ~√(4 ln n / d) 增长——n 对 d 是指数的', { size: 9 }));

  // 右：重建分解
  body.push(gradCard(UID, 'int', 368, 46, 316, 176, '#cf9d92', 9));
  body.push(cap(384, 68, '逐特征重建（式 4）：两项各有内容', { size: 10.5, weight: '650' }));
  body.push(sumBar(384, 80, 284, 'x̂_i = ‖W_:i‖² x_i + Σ_{j≠i} ⟨W_:i, W_:j⟩ x_j', 24, 9.5));
  body.push(cap(384, 126, 'self 项：范数 < 1 = 该特征以缩短的向量存储', { size: 9.5 }));
  body.push(cap(384, 142, '——范数是特征分到的带宽', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 164, 'interference 项：方向不正交造成的交叉读出', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 180, '——叠加的代价', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 204, 'neuron 激活 h_k = Σ_i W_ki x_i 是多个特征的混合坐标', { size: 9 }));

  // 稀疏判据
  body.push(gradCard(UID, 'ok', 36, 240, 648, 76, '#a9bfa9', 9));
  body.push(cap(52, 262, '叠加真正成立靠稀疏：各特征以概率 S 独立激活，干扰方差 ≈ (n−1)S/d · E[x²]（式 5）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 282, '判据 nS ≪ d：同时在线的特征数 ~nS 才是有效负载——稀疏把负载压回 d 的量级以下', { size: 9.5 }));
  body.push(cap(52, 300, '玩具模型里能扫出随稀疏度从 monosemantic（一方向一特征）到 superposition 的相变 [B，玩具设定]', { size: 9, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 332, 648, 'polysemanticity 是式 (4) 的用户界面后果：neuron 基与特征基系统性不对齐——要单义坐标就得换基（§4 的 SAE）', 26, 9.5));
  body.push(cap(36, 376, '同一条几何也解释 §2 的局限 1：与 W_U 行空间近正交的叠加分量，logit lens 天然读不到', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 392, body, { label: 'superposition：d 维球上塞 n 个近似正交方向，重建分 self 与 interference 两项；容量随 d 指数增长但稀疏判据 nS≪d 才是有效负载，neuron 多义是换基问题' }).svg();
}

/* ============================================================
 * 4.7 §6（afterHeading）— activation patching：从相关到因果
 * do(h_i ← v)（式 9）；rec(i) = (patched − corrupt)/(clean − corrupt)（式 10）；
 * 充分性（patch-clean）与必要性（zero/mean ablation）都要测；path patching 钉边。
 * ============================================================ */
function patching() {
  const UID = 'p4pt';
  const body = [gradDefs(UID, [['clean', '#ecf2ec', '#dfe9df'], ['corrupt', '#f8ebe6', '#f1d8cf'], ['patch', '#ecf0f6', '#dfe6ef']])];
  body.push(cap(36, 28, '观测工具给的是相关证据；patching 把观测换成干预——前向中把某个组件的激活强制设成指定值', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'f(x; do(h_i ← v))（式 9）：精确的执行定义，不是近似记号——加法结构保证组件输出可独立替换', 26, 10));

  const runs = [
    { g: 'clean', stroke: '#a9bfa9', x: 36, t: 'clean 跑', s: '输入 x_c（关键变量正常）', m: 'm(f(x_c))', ms: '行为指标上界' },
    { g: 'corrupt', stroke: '#cf9d92', x: 256, t: 'corrupted 跑', s: '输入 x_r（三个名字换成随机名）', m: 'm(f(x_r))', ms: '行为指标下界' },
    { g: 'patch', stroke: '#aebcd2', x: 476, t: 'patched 跑', s: 'x_r + do(h_i ← h_i(x_c))', m: 'm(f(x_r; do))', ms: '只修复组件 i' },
  ];
  runs.forEach((r, i) => {
    body.push(gradCard(UID, r.g, r.x, 88, 208, 104, r.stroke, 9));
    body.push(`<text class="dia-title" x="${r.x + 14}" y="110" font-size="11.5">${r.t}</text>`);
    body.push(`<text class="dia-sub" x="${r.x + 14}" y="130" font-size="9">${r.s}</text>`);
    body.push(`<text class="dia-title dia-mono" x="${r.x + 14}" y="156" font-size="11">${r.m}</text>`);
    body.push(`<text class="dia-sub" x="${r.x + 14}" y="176" font-size="9">${r.ms}</text>`);
    if (i > 0) body.push(edge([r.x - 12, 140], [r.x, 140], { pulse: true, dur: 1.4, delay: i * 0.4, uid: UID, eid: `r${i}` }));
  });

  body.push(sumBar(36, 210, 648, 'rec(i) = [ m(f(x_r; do(h_i ← h_i(x_c)))) − m(f(x_r)) ] / [ m(f(x_c)) − m(f(x_r)) ]（式 10）', 26, 10.5));
  body.push(cap(36, 256, '恢复率的读法（条长 ∝ rec）：', { size: 10 }));
  body.push(pbar(UID, { x: 36, y: 266, label: 'rec ≈ 1', value: 1, max: 1, w: 330, grad: 'clean', labelW: 90, suffix: ' 组件单独携带充分信息' }));
  body.push(pbar(UID, { x: 36, y: 290, label: 'rec ≈ 0', value: 0.04, max: 1, w: 330, grad: 'corrupt', delay: 0.2, labelW: 90, suffix: ' 单独无关（不排除参与组合）', hot: true }));

  body.push(cap(36, 330, '方向反过来测必要性：在 clean 跑里做 do(h_i ← 0)（zero ablation）或 do(h_i ← h̄_i)（均值 ablation）——两个方向都要测', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 344, 648, 'IOI 的 backup 教训：「必要性为假 + 充分性为真」可以并存——置零某 head 后行为仍在，不等于该 head 无功能', 26, 9.5));
  body.push(cap(36, 388, 'path patching 把干预单位从节点换成边：sender 的输出只沿「到 receiver 输入」那条路径替换——circuit 的边结构就是这样钉出来的（实验数随节点对平方增长）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 404, body, { label: 'activation patching：clean、corrupted、patched 三跑与恢复率公式，rec≈1 充分、rec≈0 单独无关；反方向 zero/mean ablation 测必要性，path patching 钉边' }).svg();
}

/* ============================================================
 * 4.8 §2（afterHeading）— MoD：逐 token 决定过不过这一层
 * r_i^l = wᵀx_i^l，top-k 过 block、其余残差直通（式 4）；静态容量（如 1/8）⟹ 均衡由构造保证。
 * ============================================================ */
function modDepth() {
  const UID = 'p4mo';
  const body = [gradDefs(UID, [['pass', '#f8ebe6', '#f1d8cf'], ['skip', '#eef1f4', '#e2e7ec'], ['panel', '#fbf7ef', '#f4ecdd']])];
  body.push(cap(36, 28, 'MoD 把 MoE 的路由从「选哪个 FFN」搬到「这个 token 要不要过这个 block」', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'x_i^{l+1} = x_i^l + f^l(x̃^l)_i（i ∈ TopK(r^l, k)）；否则 x_i^{l+1} = x_i^l（式 4，残差直通）', 26, 10));

  // token × layer 网格：选中过 block，其余直通
  body.push(gradCard(UID, 'panel', 36, 88, 648, 176, '#cbb98d', 9));
  body.push(cap(52, 110, '每层一台标量 router r_i^l = wᵀx_i^l，静态容量取序列长的固定分数（如 1/8）', { size: 10 }));
  const sel = [[3], [4], [5], [2]];
  for (let l = 0; l < 4; l++) {
    body.push(cap(96, 140 + l * 30, `层 ${l + 1}`, { size: 9.5, anchor: 'end' }));
    for (let t = 0; t < 8; t++) {
      const x = 110 + t * 68;
      const on = sel[l].includes(t);
      body.push(`<rect class="${on ? 'dia-mx-hot sig-cell' : 'dia-mx-off'}" ${on ? `style="--i:${(0.3 + l * 0.3 + t * 0.04).toFixed(2)}"` : ''} x="${x}" y="${126 + l * 30}" width="58" height="22" rx="5"/>`);
      body.push(cap(x + 29, 141 + l * 30, on ? '过 block' : '直通', { size: 8.5, anchor: 'middle', color: on ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    }
  }
  body.push(cap(52, 252, '朱砂 = 选中过 attention + FFN；虚线 = 残差直通（等效跳过该层）——逐 token 的深度不再均匀', { size: 9.5 }));

  body.push(cap(36, 288, '容量写死 ⟹ 负载均衡由构造保证、无 aux loss（与 4.5 的 expert choice 同族：选择方在 block 侧而非 token 侧）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 302, 648, '代价两项：router 的 top-k 依赖整条序列，AR 推理需要辅助预测头来近似；选中 token 的 attention 只在选中集合内闭合', 26, 9.5));
  body.push(cap(36, 346, 'early-exit 是同族更激进的版本：判定器不问「过不过这一层」而问「是否就此读出」；共同难点是可变深度与 batch 规整执行的冲突', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 364, '论文报告 iso-FLOPs 训练曲线下移、部分配置同质量每前向 FLOPs 省至一半量级（论文 claim）；成熟度：研究原型（无官方代码）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 380, body, { label: 'MoD 深度稀疏：四层乘八 token 网格，每层 router 选中的 token 过 block、其余残差直通；静态容量保证均衡，代价是 AR 需辅助预测头与深度不均匀' }).svg();
}

/* ============================================================
 * 4.8 §3（afterHeading）— differential attention：两张半维 softmax 图相减
 * DiffAttn = (softmax(Q₁K₁ᵀ/√d_h) − λ softmax(Q₂K₂ᵀ/√d_h)) V（式 5）；等 FLOPs 等参数。
 * ============================================================ */
function diffAttn() {
  const UID = 'p4da';
  const body = [gradDefs(UID, [['m1', '#f5efe2', '#ece1cb'], ['m2', '#ecf0f6', '#dfe6ef'], ['res', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, 'softmax 强迫注意力质量总和恒为 1，无关上下文上必然沉积共模质量——处方是两张图相减', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'DiffAttn(X) = ( softmax(Q₁K₁ᵀ/√d_h) − λ · softmax(Q₂K₂ᵀ/√d_h) ) V（式 5）；Q、K 逐头对半切，V 两半共享', 26, 9.5));

  const maps = [
    { g: 'm1', stroke: '#cbb98d', x: 36, t: '第一张图：信号 + 噪声', kind: 'both' },
    { g: 'm2', stroke: '#aebcd2', x: 268, t: '第二张图：专学共模噪声', kind: 'noise' },
    { g: 'res', stroke: '#a9bfa9', x: 500, t: '相减：共模被消掉', kind: 'signal' },
  ];
  maps.forEach((m) => {
    body.push(gradCard(UID, m.g, m.x, 88, 184, 176, m.stroke, 9));
    body.push(cap(m.x + 14, 110, m.t, { size: 10, weight: '650' }));
    for (let i = 0; i < 5; i++) for (let j = 0; j < 5; j++) {
      const signal = i === j;
      const noise = (i + j) % 2 === 0 && i !== j;
      let cls = 'dia-mx-off';
      if (m.kind === 'both' && (signal || noise)) cls = signal ? 'dia-mx-hot' : 'dia-mx-warm';
      if (m.kind === 'noise' && noise) cls = 'dia-mx-warm';
      if (m.kind === 'signal' && signal) cls = 'dia-mx-hot';
      body.push(`<rect class="${cls} ${cls !== 'dia-mx-off' ? 'sig-cell' : ''}" ${cls !== 'dia-mx-off' ? `style="--i:${(0.3 + (i + j) * 0.06).toFixed(2)}"` : ''} x="${m.x + 22 + j * 29}" y="${124 + i * 25}" width="25" height="21" rx="3"/>`);
    }
    body.push(cap(m.x + 14, 256, m.kind === 'both' ? '朱砂 = 信号 · 赭 = 共模噪声' : m.kind === 'noise' ? '只留共模噪声（示意）' : '只剩信号（示意）', { size: 8.5 }));
  });
  body.push(cap(244, 164, '−λ', { mono: true, size: 15, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(464, 176, '=', { mono: true, size: 15, anchor: 'middle' }));
  body.push(edge([220, 176], [268, 176], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 's' }));
  body.push(edge([452, 176], [500, 176], { pulse: true, dur: 1.4, delay: 0.7, uid: UID, eid: 'r' }));

  body.push(cap(36, 290, 'λ 是逐头可学标量（论文用指数差参数化与分层初始化）；两张半维图合计开销与一张全维图持平——等 FLOPs 等参数', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 304, 648, '与差分放大器的共模抑制结构相同：第一张图学「信号 + 噪声」、第二张专学噪声，相减消噪——sink 与熵稀释在 4.2 / 4.6 被诊断、这里被造进算子', 26, 9.5));
  body.push(cap(36, 348, '论文在 10⁹ 参数量级对照报告 iso-算力下 LM loss 更低、长上下文检索与 ICL 稳定性改善（论文 claim）；成熟度：研究原型', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 364, body, { label: 'differential attention：Q K 对半切得两张半维 softmax 图，第一张含信号与共模噪声、第二张专学噪声，相减 λ 倍后只剩信号；等 FLOPs 等参数' }).svg();
}

/* ============================================================
 * 4.8 §4（afterHeading）— TTT：隐状态 = 小模型权重，递推即梯度下降
 * W_i = W_{i−1} − η∇_W L(W_{i−1}; x_i)，z_i = W_i x_i（式 6）。
 * ============================================================ */
function tttState() {
  const UID = 'p4tt';
  const body = [gradDefs(UID, [['w', '#f5efe2', '#ece1cb'], ['gd', '#f8ebe6', '#f1d8cf'], ['out', '#ecf0f6', '#dfe6ef']])];
  body.push(cap(36, 28, 'TTT 把 RNN 的隐状态直接换成一个小模型的权重：递推本身就是梯度下降', { size: 12, color: 'var(--ink-soft)' }));
  body.push(sumBar(36, 44, 648, 'W_i = W_{i−1} − η ∇_W L(W_{i−1}; x_i)，z_i = W_i x_i（式 6）；L 是自监督重构损失，如 ‖Wx_i − x_i‖²', 26, 10));

  body.push(gradCard(UID, 'w', 60, 100, 150, 62, '#cbb98d', 9));
  body.push(`<text class="dia-title dia-mono" x="135" y="125" text-anchor="middle" font-size="12.5">W_{i−1}</text>`);
  body.push(`<text class="dia-sub" x="135" y="145" text-anchor="middle" font-size="9">上一步的状态 = 小模型权重</text>`);
  body.push(gradCard(UID, 'gd', 280, 100, 180, 62, '#cf9d92', 9));
  body.push(`<text class="dia-title dia-mono" x="370" y="125" text-anchor="middle" font-size="12">−η ∇_W L(W; x_i)</text>`);
  body.push(`<text class="dia-sub" x="370" y="145" text-anchor="middle" font-size="9">吃当前 token，走一步内环 GD</text>`);
  body.push(gradCard(UID, 'w', 530, 100, 130, 62, '#cbb98d', 9));
  body.push(`<text class="dia-title dia-mono" x="595" y="125" text-anchor="middle" font-size="12.5">W_i</text>`);
  body.push(`<text class="dia-sub" x="595" y="145" text-anchor="middle" font-size="9">新状态</text>`);
  body.push(edge([210, 131], [280, 131], { pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(280, 131, 1, 0));
  body.push(edge([460, 131], [530, 131], { pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(530, 131, 1, 0));
  const loop = 'M 595 162 C 595 196, 135 196, 135 162';
  body.push(`<path class="dia-edge dash" d="${loop}"/>`);
  body.push(easePulse(loop, 0.8, 2.2));
  body.push(arrowHead(135, 162, 0, -1));
  body.push(cap(365, 208, '下一个 token 继续同一回路', { size: 9.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'out', 280, 214, 180, 44, '#aebcd2', 9));
  body.push(`<text class="dia-title dia-mono" x="370" y="234" text-anchor="middle" font-size="11.5">读出 z_i = W_i x_i</text>`);
  body.push(`<text class="dia-sub" x="370" y="250" text-anchor="middle" font-size="9">状态即模型</text>`);
  body.push(edge([595, 162], [460, 226], { pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'c' }));

  const cmp = [
    ['TTT-Linear', 'W 是矩阵，与 4.3 的 DeltaNet「对当前联想做一步在线 GD」严格同族'],
    ['TTT-MLP', '状态换成两层 MLP，容量不再受 4.3 矩阵状态 rank 界约束（该上界针对线性读出）'],
  ];
  cmp.forEach(([t, s], i) => {
    const x = 36 + i * 332;
    body.push(gradCard(UID, i ? 'out' : 'gd', x, 276, 316, 62, i ? '#aebcd2' : '#cf9d92', 9));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="298" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="318" font-size="9">${s.slice(0, 26)}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="332" font-size="9">${s.slice(26)}</text>`);
  });
  body.push(cap(36, 360, '训练侧用 mini-batch 内循环恢复并行度，复杂度与 linear attention 同阶；论文对照止于 1.3B 参数量级。成熟度：研究原型', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 374, 648, '相邻坐标：looped-depth recurrence——同一 block 权重按深度循环调用 r 次，参数不变、有效深度乘 r；与 MoD 对偶，也用串行步数换模型规模', 26, 9.5));
  return scene(720, 414, body, { label: 'TTT：隐状态是小模型权重，每步吃当前 token 走一步内环 GD 再读出；TTT-Linear 与 DeltaNet 同族、TTT-MLP 不受矩阵 rank 界；looped-depth 是相邻坐标' }).svg();
}

/* ============================================================
 * 4.8 §5（afterHeading）— 负载形态反转：test-time scaling 与 agentic
 * 生成量 10²–10³ → 10³–10⁵；四堵墙从长尾变默认；agentic = 会话单调变长 + 前缀高度共享。
 * ============================================================ */
function workloadShift() {
  const UID = 'p4ws';
  const body = [gradDefs(UID, [['tt', '#f8ebe6', '#f1d8cf'], ['ag', '#ecf0f6', '#dfe6ef'], ['ind', '#ecf2ec', '#dfe9df']])];
  body.push(cap(36, 28, '前四节是「新算子」；这一节是两个已经在 serving 成本上兑现的需求侧变化，方向相同', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'tt', 36, 46, 316, 176, '#cf9d92', 9));
  body.push(cap(52, 68, 'test-time scaling：长推理链', { size: 11, weight: '650' }));
  body.push(cap(52, 90, '单次请求生成量：10²–10³ → 10³–10⁵ token', { mono: true, size: 9.5 }));
  body.push(cap(52, 110, '链全程驻留 context ⟹ 4.6 的四堵墙从长尾需求', { size: 9.5 }));
  body.push(cap(52, 126, '变为默认约束', { size: 9.5 }));
  body.push(cap(52, 146, 'KV cache 随链长线性增长 ⟹ MLA / DSA / KDA', { size: 9.5 }));
  body.push(cap(52, 162, '的受益面直接抬高', { size: 9.5 }));
  body.push(cap(52, 182, '串行 decode 步数放大 ⟹ MTP 类摊薄从加速器', { size: 9.5 }));
  body.push(cap(52, 198, '变成标配；1.3 的推理侧占比上移', { size: 9.5 }));

  body.push(gradCard(UID, 'ag', 368, 46, 316, 176, '#aebcd2', 9));
  body.push(cap(384, 68, 'agentic：多轮工具调用', { size: 11, weight: '650' }));
  body.push(cap(384, 90, '每轮把工具返回 append 进 context：', { size: 9.5 }));
  body.push(cap(384, 106, '会话单调变长，且前缀高度共享', { size: 9.5 }));
  body.push(cap(384, 126, '(a) 前缀复用成为 serving 一级优化', { size: 9.5 }));
  body.push(cap(384, 142, '（调度与命中归 inference 2.2）；长窗与', { size: 9.5 }));
  body.push(cap(384, 158, '有效上下文成为默认指标而非宣传数字', { size: 9.5 }));
  body.push(cap(384, 178, '(b) 会话状态 = KV cache 的持久化、分叉与回滚', { size: 9.5 }));
  body.push(cap(384, 194, '边际成本由固定状态层与稀疏检索层决定', { size: 9.5 }));

  body.push(gradCard(UID, 'ind', 36, 240, 648, 62, '#a9bfa9', 9));
  body.push(cap(52, 262, '工业佐证（成熟度：工业现实）', { size: 11, weight: '650' }));
  body.push(cap(52, 282, 'DeepSeek-V3.2 把 top-2048 稀疏检索带上 128K serving；Kimi K3 以 KDA 主干加 1M 上下文上架', { size: 9.5 }));
  body.push(cap(52, 296, '稀疏层与线性层的工业化，正是推理链经济学的直接产物', { size: 9, color: 'var(--ink-faint)' }));
  body.push(sealCallout(36, 318, 648, '链式生成的串行延迟由 MTP（4.5）与 §1 的并行解码对冲——架构侧的受益面与负载形态一起移动', 26, 9.5));
  return scene(720, 358, body, { label: '负载形态反转：test-time scaling 把生成量推到 10³–10⁵ 使四堵墙成默认约束，agentic 让会话单调变长且前缀共享；DeepSeek-V3.2 与 Kimi K3 是工业佐证' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  // 4.1 KV 压缩与精确 attention
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', replacesBlock: 0, title: 'MHA / GQA / MQA：谁和谁共享一对 K/V', svg: mhaGqaMqa },
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', replacesBlock: 1, title: 'MLA 数据流：cache 只存 512 维 latent + 64 维旋转 key', svg: mlaFlow },
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', replacesBlock: 2, title: 'FlashAttention tiling：scores 从生到死不落 HBM', svg: flashTiling },
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', afterHeading: /^## 1\. /, title: '两个开销两条战线：cache 16 GiB / 512 GiB vs scores 单层 2 TiB', svg: twoFronts },
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', afterHeading: /^### 4\.1 /, title: 'RoPE × 低秩冲突：R 卡在中间，三条出路逐一封死', svg: ropeConflict },
  { slug: '04-modern-architectures/01-kv-compression-and-exact-attention', afterHeading: /^### 5\.2 /, title: 'online softmax 数值例：换基准 ×0.0498，和式逐位不变', svg: onlineSoftmax },
  // 4.2 稀疏注意力
  { slug: '04-modern-architectures/02-sparse-attention', replacesBlock: 0, title: 'SWA 窗口 pattern 与逐层感受野左扩', svg: swaField },
  { slug: '04-modern-architectures/02-sparse-attention', replacesBlock: 1, title: 'NSA 三分支 + 门控合并：每 query 只读 7.4% 的 key 位', svg: nsaBranches },
  { slug: '04-modern-architectures/02-sparse-attention', replacesBlock: 2, title: 'DSA：indexer 打分取 top-2048，每步 144 MB vs 9.2 GB', svg: dsaIndexer },
  { slug: '04-modern-architectures/02-sparse-attention', afterHeading: /^## 3\. /, title: 'Gemma 3 的 5:1 混合层：attention 算力只剩约 18%', svg: gemmaMix },
  { slug: '04-modern-architectures/02-sparse-attention', afterHeading: /^## 4\. /, title: 'attention sink：抽掉归一化出口，剩余列放大 10× / 100×', svg: sinkExit },
  { slug: '04-modern-architectures/02-sparse-attention', afterHeading: /^## 7\. /, title: 'MoBA 块路由：均值池化打分、top-k 选块、当前块恒选', svg: mobaRoute },
  { slug: '04-modern-architectures/02-sparse-attention', afterHeading: /^## 8\. /, title: '召回是软肋：三类失败模式与各家保底结构', svg: recallRisk },
  // 4.3 linear attention 与 SSM
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', replacesBlock: 0, title: '同一状态方程的三种算图：parallel / recurrent / chunkwise', svg: threeGraphs },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 1\. /, title: '结合律重排：先算核矩阵还是先算状态，差 T/(2d) 倍', svg: assocReorder },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 4\. /, title: 'RetNet 衰减 γ：半衰期 69 步 vs 693 步', svg: retnetDecay },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 5\. /, title: 'DeltaNet：一步在线 GD = 定点擦除 + 只写预测误差', svg: deltaRule },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 6\. /, title: 'GDN 三个旋钮与 GDN-2 的 erase/write 解耦', svg: gdnGates },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 9\. /, title: 'Mamba/S6：ZOH 离散化 + Δ 作为逐时刻读写门', svg: zohSelectivity },
  { slug: '04-modern-architectures/03-linear-attention-and-ssm', afterHeading: /^## 10\. /, title: '固定状态的回忆上界：d_k 对预算与信噪比塌陷', svg: recallBound },
  // 4.4 hybrid
  { slug: '04-modern-architectures/04-hybrid-architectures', replacesBlock: 0, title: 'Qwen3-Next 一个周期：3 GDN + 1 gated attention，斜率 ÷4', svg: hybridPeriod },
  { slug: '04-modern-architectures/04-hybrid-architectures', afterHeading: /^## 4\. /, title: 'Kimi Linear：full 层为什么敢关 RoPE（NoPE 双重论证）', svg: kimiNope },
  { slug: '04-modern-architectures/04-hybrid-architectures', afterHeading: /^## 8\. /, title: '设计空间三旋钮与远未填满的层型网格', svg: designSpace },
  // 4.5 MoE 与 MTP
  { slug: '04-modern-architectures/05-moe', replacesBlock: 0, title: 'MTP 模块流：真实前缀 + 共享 Emb/OutHead 预测次一 token', svg: mtpFlow },
  { slug: '04-modern-architectures/05-moe', afterHeading: /^## 1\. /, title: 'MoE 解耦：参数 ×N_e、FLOPs ×(k+K_s)，稀疏度 25%→2.1%', svg: moeDecouple },
  { slug: '04-modern-architectures/05-moe', afterHeading: /^### 2\.2 /, title: 'aux loss 三步：协方差分解、对角最小性、均值回复梯度', svg: auxLoss },
  { slug: '04-modern-architectures/05-moe', afterHeading: /^### 3\.2 /, title: 'V3 路由：偏置只进选择、组限定把扇出压到 4 节点', svg: v3Routing },
  { slug: '04-modern-architectures/05-moe', afterHeading: /^### 6\.2 /, title: 'self-speculative：α = 1 − D_TV，期望产出 1 + α', svg: specAccept },
  // 4.6 长上下文
  { slug: '04-modern-architectures/06-long-context', replacesBlock: 0, title: 'Ring Attention：Q 驻留、KV 环流、online softmax 累算', svg: ringAttention },
  { slug: '04-modern-architectures/06-long-context', afterHeading: /^## 1\. /, title: '四堵墙：算力 / 显存 / 熵稀释 / 角度出域，各付各的', svg: fourWalls },
  { slug: '04-modern-architectures/06-long-context', afterHeading: /^### 2\.5 /, title: 'dual-chunk：key 编号循环、query 三张表，上界恒为 W−1', svg: dualChunk },
  { slug: '04-modern-architectures/06-long-context', afterHeading: /^## 4\. /, title: '扩窗训练配方：六阶段抬窗 + 长文档上采样', svg: stagedExt },
  { slug: '04-modern-architectures/06-long-context', afterHeading: /^## 5\. /, title: 'claimed vs effective：needle 全绿不够，RULER 四类才够', svg: claimedEffective },
  // 4.7 可解释性
  { slug: '04-modern-architectures/07-interpretability-primer', replacesBlock: 0, title: 'residual stream 总线：可读、可删、可换', svg: streamBus },
  { slug: '04-modern-architectures/07-interpretability-primer', replacesBlock: 1, title: 'SAE：h → 稀疏特征 z → 重构 ĥ，L1 shrinkage 与两族修正', svg: saeFlow },
  { slug: '04-modern-architectures/07-interpretability-primer', replacesBlock: 2, title: 'IOI circuit：三类 head 接力把 Mary 的 logit 抬起来', svg: ioiCircuit },
  { slug: '04-modern-architectures/07-interpretability-primer', afterHeading: /^## 3\. /, title: 'superposition：n > d 的近似正交编码与稀疏判据 nS ≪ d', svg: superposition },
  { slug: '04-modern-architectures/07-interpretability-primer', afterHeading: /^## 6\. /, title: 'activation patching：三跑对照与恢复率，充分性与必要性都要测', svg: patching },
  // 4.8 前沿
  { slug: '04-modern-architectures/08-frontier-outlook', replacesBlock: 0, title: 'masked diffusion：前向逐 token 腐蚀 × 反向联合去掩码', svg: diffusionMask },
  { slug: '04-modern-architectures/08-frontier-outlook', afterHeading: /^## 2\. /, title: 'MoD：逐 token 决定过不过这一层，其余残差直通', svg: modDepth },
  { slug: '04-modern-architectures/08-frontier-outlook', afterHeading: /^## 3\. /, title: 'differential attention：两张半维 softmax 图相减消共模', svg: diffAttn },
  { slug: '04-modern-architectures/08-frontier-outlook', afterHeading: /^## 4\. /, title: 'TTT：隐状态 = 小模型权重，递推即梯度下降', svg: tttState },
  { slug: '04-modern-architectures/08-frontier-outlook', afterHeading: /^## 5\. /, title: '负载形态反转：长推理链与多轮工具调用把四堵墙变默认', svg: workloadShift },
];
