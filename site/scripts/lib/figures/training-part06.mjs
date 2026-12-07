// training Part 6（06-megatron-and-stacks）场景图：替换各章无语言围栏 ASCII 块 + 主要节签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言参考试点 gpu-p02.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_ID（勿自建 per-scene defs）；所有 pulse begin < 3.5s。
// 数字与机制措辞全部来自章节原文（6.1 §1-§8、6.2 §1/§2/§4、6.3 §1/§2/§5/§6）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的缓动脉冲（spline 配速：端点慢中段快）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;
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

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 卡内左对齐标题 + 副标（cap 自动转义）
const cardText = (body, x, y, title, sub, ts = 10.5, ss = 8.5, titleColor = 'var(--ink)', monoTitle = false) => {
  body.push(cap(x, y, title, { size: ts, weight: 650, color: titleColor, mono: monoTitle }));
  if (sub) body.push(cap(x, y + 15, sub, { size: ss, color: titleColor === 'var(--paper-raised)' ? 'var(--paper-raised)' : 'var(--ink-faint)', mono: monoTitle }));
};

/* ============================================================
 * 6.1 §1（block 0）— megatron/core 三层代码地图
 * ============================================================ */
function repoMap() {
  const UID = 'tr61t';
  const body = [];
  body.push(gradDefs(UID, [['conn', '#eef1f4', '#e2e7ec'], ['split', '#f7edde', '#f0e1c8'], ['group', '#f0f0f4', '#e4e4ea'], ['chip', '#fbf7ef', '#f4ecdd'], ['side', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, 'megatron/core 代码地图：三层各回答一个问题——算子怎么切、怎么接成层、rank 怎么分组', { size: 12, color: 'var(--ink-soft)' }));

  const chip = (g, x, y, w, h, title, sub, ts = 9.5, ss = 8) => {
    body.push(gradCard(UID, g, x, y, w, h, '#cbb98d', 7));
    body.push(cap(x + 10, y + 14, title, { mono: true, size: ts, weight: 650 }));
    body.push(cap(x + 10, y + 27, sub, { size: ss, color: 'var(--ink-faint)' }));
  };

  body.push(gradCard(UID, 'conn', 36, 52, 648, 100, '#aebcd2'));
  body.push(cap(52, 78, 'transformer/', { mono: true, size: 13, weight: 650 }));
  body.push(cap(52, 98, '切好的算子怎么接成一层', { size: 9.5, color: 'var(--ink-faint)' }));
  chip('chip', 256, 62, 196, 34, 'attention.py', 'qkv + attn + proj');
  chip('chip', 462, 62, 196, 34, 'mlp.py', 'fc1 + act + fc2');
  chip('chip', 256, 100, 196, 34, 'transformer_layer.py', 'norm 位置与残差');
  chip('chip', 462, 100, 196, 34, 'transformer_config.py', 'sequence_parallel 开关');

  body.push(gradCard(UID, 'split', 36, 168, 648, 100, '#cbb98d'));
  body.push(cap(52, 194, 'tensor_parallel/', { mono: true, size: 13, weight: 650 }));
  body.push(cap(52, 214, '单个矩阵乘怎么切 · 本章主场', { size: 9.5, color: 'var(--ink-faint)' }));
  chip('chip', 256, 178, 196, 34, 'layers.py', 'Column / Row / Vocab 三原语');
  chip('chip', 462, 178, 196, 34, 'mappings.py', 'f/g 与 SP 边界算子');
  chip('chip', 256, 216, 128, 34, 'random.py', '按分片 RNG · §7', 9, 7.5);
  chip('chip', 394, 216, 128, 34, 'cross_entropy.py', '词表并行 CE · §5', 8.5, 7.5);
  chip('chip', 532, 216, 126, 34, 'utils.py', 'divide / VocabUtility', 9, 7.5);

  body.push(gradCard(UID, 'group', 36, 284, 648, 56, '#b6b6c4'));
  body.push(cap(52, 308, 'parallel_state.py', { mono: true, size: 13, weight: 650 }));
  body.push(cap(52, 328, 'rank 怎么分组', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(256, 316, '进程组树：initialize_model_parallel（5.5 的 group 树，代码讲解见 6.2）', { size: 9.5, color: 'var(--ink-faint)' }));

  const side = [['pipeline_parallel/', '1F1B 调度 · 6.2'], ['optimizer/', 'dist-opt · 6.2'], ['dist_checkpointing/', '并行度无关 ckpt'], ['models/', '模型定义'], ['datasets/', '数据管线']];
  side.forEach(([t, s], i) => {
    const x = 36 + i * 131;
    body.push(gradCard(UID, 'side', x, 356, 121, 48, '#9fb0c6', 7));
    body.push(cap(x + 8, 374, t, { mono: true, size: 8.5, weight: 650 }));
    body.push(cap(x + 8, 390, s, { size: 7.5, color: 'var(--ink-faint)' }));
  });

  body.push(`<rect x="36" y="416" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 433, '读法：5.1 的公式落在切分层，本章的接线在连接层；进程组树与调度的代码讲解见 6.2', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 456, body, { label: 'megatron/core 三层代码地图：transformer 连接层、tensor_parallel 切分层、parallel_state 分组层，及其余模块' }).svg();
}

/* ============================================================
 * 6.1 §2（afterHeading）— f/g 互为镜像
 * ============================================================ */
function fgMirror() {
  const UID = 'tr61f';
  const body = [];
  body.push(gradDefs(UID, [['fwd', '#eef1f4', '#e2e7ec'], ['bwd', '#f7edde', '#f0e1c8'], ['comm', '#c4503f', '#a83228'], ['id', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'f 与 g 互为镜像：前向直通的，反向求和；前向求和的，反向直通', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, title, sub, white = false) => {
    body.push(gradCard(UID, g, x, y, 130, 40, white ? '#a83228' : '#aebcd2', 8));
    cardText(body, x + 12, y + 17, title, sub, 10.5, 8.5, white ? 'var(--paper-raised)' : 'var(--ink)');
  };
  const flow = (xa, xb, y, delay, left = false) => {
    body.push(edge(left ? [xb, y] : [xa, y], left ? [xa, y] : [xb, y], { pulse: true, dur: 1.2, delay, uid: UID, eid: `e${xa}${xb}${y}`, arrow: false }));
    body.push(arrowHead(left ? xa : xb, y, left ? -1 : 1, 0));
  };

  body.push(zone({ x: 36, y: 52, w: 648, h: 156, label: 'f · 列切层输入侧：前向直通 / 反向求和' }));
  card('bwd', 56, 88, '输入 X', '组内全量');
  card('id', 216, 88, 'f 前向', '恒等 · 无通信');
  card('fwd', 376, 88, '本地 GEMM', 'Y_i = X A_i');
  card('fwd', 536, 88, '输出 Y_i', '保持分片');
  flow(186, 216, 108, 0); flow(346, 376, 108, 0.25); flow(506, 536, 108, 0.5);
  card('bwd', 536, 152, 'ȳ 上游梯度', '从输出侧回传');
  card('bwd', 376, 152, '本地反向', '输入梯度部分和');
  card('comm', 216, 152, 'f 反向', 'all-reduce 求和', true);
  card('id', 56, 152, '全量 ∂L/∂X', '喂给上一层');
  flow(536, 506, 172, 0.8, true); flow(376, 346, 172, 1.05, true); flow(216, 186, 172, 1.3, true);

  body.push(zone({ x: 36, y: 224, w: 648, h: 156, label: 'g · 行切层输出侧：前向求和 / 反向直通' }));
  card('bwd', 56, 260, 'X_i 分片', '部分输入');
  card('fwd', 216, 260, '本地部分积', 'X_i B_i');
  card('comm', 376, 260, 'g 前向', 'all-reduce 求和', true);
  card('id', 536, 260, '全量 Y', 'Σ X_i B_i');
  flow(186, 216, 280, 0); flow(346, 376, 280, 0.25); flow(506, 536, 280, 0.5);
  card('bwd', 536, 324, 'ȳ 上游梯度', '从输出侧回传');
  card('id', 376, 324, 'g 反向', '直通 · 各 rank 同 ȳ');
  card('fwd', 216, 324, '本地反向', '算权重梯度');
  card('fwd', 56, 324, '分片梯度', '各自持有');
  flow(536, 506, 344, 0.8, true); flow(376, 346, 344, 1.05, true); flow(216, 186, 344, 1.3, true);

  body.push(`<rect x="36" y="396" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 413, '镜像的根源：求和的反向仍是求和（∂L/∂x_i = ∂L/∂y）；框架推不出这种行为，必须手写 autograd.Function', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 438, 'all-reduce 在 TP 组内做；group size 为 1 时 _reduce 短路直通', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 452, body, { label: 'f 与 g 镜像算子：f 前向恒等反向 all-reduce，g 前向 all-reduce 反向恒等，前向与反向数据流相反' }).svg();
}

/* ============================================================
 * 6.1 §3（afterHeading）— 列切小数字讲解
 * ============================================================ */
function colSplit() {
  const UID = 'tr61c';
  const body = [];
  body.push(gradDefs(UID, [['x', '#f3f1ea', '#e8e5dc'], ['w0', '#f7edde', '#f0e1c8'], ['w1', '#e9edf2', '#d9e1ea'], ['out', '#ecf2ec', '#dfe9df'], ['chip', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '列切：权重按输出列切开，每个 rank 只算自己那几列——前向零通信', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'x', 36, 76, 120, 150, '#c6c0af'));
  body.push(cap(52, 100, '输入 X', { size: 12, weight: 650 }));
  body.push(cap(52, 120, '[s, 8] 组内全量', { mono: true, size: 9.5, color: 'var(--ink-faint)' }));
  for (let r = 0; r < 4; r++) for (let c = 0; c < 8; c++)
    body.push(`<rect x="${52 + c * 11}" y="${150 + r * 11}" width="9" height="9" rx="2" fill="#e7e3d8" stroke="#c6c0af" stroke-width="0.6"/>`);
  body.push(cap(52, 208, 's 行 × 8 列', { size: 8, color: 'var(--ink-faint)' }));

  body.push(cap(200, 66, '权重 A [8×8] 按列切', { size: 9.5, color: 'var(--ink-soft)' }));
  for (let r = 0; r < 8; r++) for (let c = 0; c < 8; c++)
    body.push(`<rect x="${200 + c * 17}" y="${80 + r * 17}" width="15" height="15" rx="3" fill="url(#${UID}-${c < 4 ? 'w0' : 'w1'})" stroke="${c < 4 ? '#cbb98d' : '#9fb0c6'}" stroke-width="0.8"/>`);
  body.push(`<path class="dia-edge dash" d="M 267 80 V 216"/>`);
  body.push(cap(233, 232, 'rank 0', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(301, 232, 'rank 1', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(233, 246, 'A_1 [8×4]', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(301, 246, 'A_2 [8×4]', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'w0', 400, 76, 130, 56, '#cbb98d'));
  cardText(body, 416, 100, 'Y_1 = X A_1', '[s, 4] · rank 0', 10.5, 8.5, 'var(--ink)', true);
  body.push(gradCard(UID, 'w1', 400, 148, 130, 56, '#9fb0c6'));
  cardText(body, 416, 172, 'Y_2 = X A_2', '[s, 4] · rank 1', 10.5, 8.5, 'var(--ink)', true);
  body.push(gradCard(UID, 'out', 560, 112, 124, 64, '#a9bfa9'));
  cardText(body, 576, 138, '拼接 = 全量 Y', '[s, 8]', 10.5, 9);
  body.push(cap(400, 234, '层内输出保持分片，直接喂行切层', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(edge([156, 151], [200, 147], { pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'xw', arrow: false }));
  body.push(arrowHead(200, 147, 1, 0));
  // rank 0 → Y_1：从暖色半块右缘顶端出发，绕过 rank 1 半块上方进 Y_1（不穿格、不压表头）
  const w1Path = 'M 266 80 C 266 68, 330 66, 400 104';
  body.push(`<path class="dia-edge" d="${w1Path}"/>`);
  body.push(pathPulse(w1Path, { dur: 1.3, delay: 0.3 }));
  body.push(arrowHead(400, 104, 1, 0));
  body.push(edge([334, 164], [400, 176], { pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'w2', arrow: false }));
  body.push(arrowHead(400, 176, 1, 0));
  body.push(`<path class="dia-edge dash" d="M 530 104 C 548 104, 548 130, 560 132"/>`);
  body.push(`<path class="dia-edge dash" d="M 530 176 C 548 176, 548 156, 560 156"/>`);
  body.push(cap(600, 100, 'gather 才拼', { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 262, '三段式为什么省中间通信：', { size: 10, color: 'var(--ink-soft)' }));
  const seg = [['列切 → 分片输出', 36, 170], ['激活函数在分片上本地算', 236, 210], ['行切 → 求和', 476, 208]];
  seg.forEach(([t, x, w], i) => {
    body.push(gradCard(UID, 'chip', x, 272, w, 36, '#cbb98d', 8));
    body.push(cap(x + w / 2, 294, t, { size: 9.5, anchor: 'middle', weight: 650 }));
    if (i < 2) { body.push(edge([x + w, 290], [seg[i + 1][1], 290], { pulse: true, dur: 1.1, delay: 0.8 + i * 0.3, uid: UID, eid: `s${i}`, arrow: false })); body.push(arrowHead(seg[i + 1][1], 290, 1, 0)); }
  });
  body.push(cap(36, 328, '逐元素算子作用在分片 Y_i 上不需要通信——这是「列切 + 激活 + 行切」省掉中间通信的原因（5.1）', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="344" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 361, '反向：输入 X 全量，各 rank 算出的输入梯度是部分和——经 f 做 all-reduce 求和（§2）', { size: 10, color: 'var(--seal-deep)' }));

  return scene(720, 384, body, { label: '列切小数字：输入 [s,8] 全量，权重 [8,8] 按列切成两个 [8,4]，各 rank 输出 [s,4]，拼接得全量；三段式省中间通信' }).svg();
}

/* ============================================================
 * 6.1 §4（afterHeading）— 行切 + bias 只在求和后加一次
 * ============================================================ */
function rowSplit() {
  const UID = 'tr61r';
  const body = [];
  body.push(gradDefs(UID, [['in', '#f3f1ea', '#e8e5dc'], ['w', '#f7edde', '#f0e1c8'], ['part', '#e9edf2', '#d9e1ea'], ['sum', '#c4503f', '#a83228'], ['out', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, '行切：输入与权重一起切，各 rank 算部分积，求和得全量——bias 只在求和后加一次', { size: 12, color: 'var(--ink-soft)' }));

  const lane = (y, tag, d) => {
    body.push(cap(36, y - 6, `rank ${tag}`, { mono: true, size: 9, color: 'var(--ink-faint)' }));
    body.push(gradCard(UID, 'in', 36, y, 96, 48, '#c6c0af', 8));
    cardText(body, 48, y + 20, `X_${tag}`, '[s, 4]', 11, 8.5, 'var(--ink)', true);
    body.push(gradCard(UID, 'w', 148, y, 96, 48, '#cbb98d', 8));
    cardText(body, 160, y + 20, `B_${tag}`, '[4, 8]', 11, 8.5, 'var(--ink)', true);
    body.push(gradCard(UID, 'part', 260, y, 128, 48, '#9fb0c6', 8));
    cardText(body, 272, y + 20, `X_${tag} B_${tag}`, '部分积 [s, 8]', 11, 8.5, 'var(--ink)', true);
    body.push(edge([132, y + 24], [148, y + 24], { pulse: true, dur: 1.1, delay: d, uid: UID, eid: `a${tag}`, arrow: false }));
    body.push(arrowHead(148, y + 24, 1, 0));
    body.push(edge([244, y + 24], [260, y + 24], { pulse: true, dur: 1.1, delay: d + 0.2, uid: UID, eid: `b${tag}`, arrow: false }));
    body.push(arrowHead(260, y + 24, 1, 0));
  };
  lane(70, 1, 0); lane(142, 2, 0.3);

  body.push(gradCard(UID, 'sum', 420, 106, 110, 60, '#a83228'));
  cardText(body, 436, 132, 'g：求和', 'all-reduce', 11.5, 9, 'var(--paper-raised)');
  body.push(edge([388, 94], [420, 124], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 's1', arrow: false }));
  body.push(arrowHead(420, 124, 1, 0));
  body.push(edge([388, 166], [420, 148], { pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 's2', arrow: false }));
  body.push(arrowHead(420, 148, 1, 0));

  body.push(gradCard(UID, 'out', 560, 106, 124, 60, '#a9bfa9'));
  cardText(body, 576, 132, 'Y + bias', '全量 [s, 8]', 11, 8.5);
  body.push(edge([530, 136], [560, 136], { pulse: true, dur: 1.1, delay: 1.0, uid: UID, eid: 'o', arrow: false }));
  body.push(arrowHead(560, 136, 1, 0));
  body.push(cap(545, 100, 'bias 加一次', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 错误顺序面板
  body.push(`<rect x="36" y="210" width="648" height="84" rx="8" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(52, 232, '错误顺序：先加 bias 再 all-reduce', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  const bad = [['部分积 + bias', 52, 150], ['all-reduce 求和', 232, 150], ['Y + t·bias（放大 t 倍）', 412, 180]];
  bad.forEach(([t, x, w], i) => {
    body.push(gradCard(UID, 'bad', x, 244, w, 32, '#cf9d92', 7));
    body.push(cap(x + w / 2, 264, t, { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: 650 }));
    if (i < 2) { body.push(edge([x + w, 260], [bad[i + 1][1], 260], { pulse: true, dur: 1.1, delay: 1.2 + i * 0.3, uid: UID, eid: `bad${i}`, arrow: false })); body.push(arrowHead(bad[i + 1][1], 260, 1, 0)); }
  });
  body.push(cap(52, 288, 'bias 被求和放大 t 倍：t=2 时翻倍。正确做法是求和之后只加一次（上方主链）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 318, 'input_is_parallel=True：上游列切输出天然分片，省一次 scatter；独立使用时 forward 先调 scatter 补切', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 338, 'skip_bias_add=True：bias 不在层内加，作为返回值交给调用方与后续逐元素算子融合', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 356, body, { label: '行切小数字：两个 rank 各算部分积 [s,8]，g 求和得全量再加一次 bias；错误顺序先加 bias 会被放大 t 倍' }).svg();
}

/* ============================================================
 * 6.1 §6（block 1）— TransformerLayer 的 TP 接线讲解
 * ============================================================ */
function megatronLayer() {
  const UID = 'tr61a';
  const body = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e8e5dc'], ['norm', '#ecf2ec', '#dfe9df'], ['f', '#f5efe2', '#ece2cc'], ['proj', '#e9edf2', '#d9e1ea'], ['attn', '#f9eeea', '#f1d8cf'], ['g', '#c4503f', '#a83228'], ['op', '#f0f0f4', '#e4e4ea']]));

  body.push(cap(36, 26, '一层 TransformerLayer 的 TP 接线：通信只发生在「回到全量」的两个 g 点', { size: 12, color: 'var(--ink-soft)' }));

  const strokeOf = { data: '#c6c0af', norm: '#a9bfa9', f: '#cbb98d', proj: '#9fb0c6', attn: '#cf9d92', g: '#a83228', op: '#b6b6c4' };
  const mk = (x, y, w, role, title, sub) => {
    body.push(gradCard(UID, role, x, y, w, 36, strokeOf[role], 8));
    const white = role === 'g';
    cardText(body, x + 12, y + 15, title, sub, 10.5, 8, white ? 'var(--paper-raised)' : 'var(--ink)');
    return { x, y, w, h: 36, top: [x + w / 2, y], bottom: [x + w / 2, y + 36], left: [x, y + 18], right: [x + w, y + 18] };
  };

  const L = [
    mk(60, 52, 250, 'data', 'x [s,b,h]', 'TP 组内全量；SP 时残差流 [s/t,b,h]'),
    mk(60, 104, 250, 'norm', 'input_layernorm', '逐 token · 权重复制 · SP 区段'),
    mk(60, 156, 250, 'f', 'f：前向直通', '反向 all-reduce；SP 换 all-gather'),
    mk(60, 208, 250, 'proj', 'linear_qkv · 列切', 'gather_output=False · 每 rank 持 head 行块'),
    mk(60, 260, 250, 'attn', 'RoPE + core_attention', '逐 head 逐 position · 本地 · 零通信'),
    mk(60, 312, 250, 'proj', 'linear_proj · 行切', 'input_is_parallel=True · 输出部分和'),
    mk(60, 364, 250, 'g', 'g① all-reduce', '第 1 次集合通信 · SP 换 reduce-scatter'),
  ];
  const R = [
    mk(400, 52, 260, 'norm', 'pre_mlp_layernorm', '逐 token · 权重复制 · SP 区段'),
    mk(400, 104, 260, 'f', 'f：前向直通', '反向 all-reduce'),
    mk(400, 156, 260, 'proj', 'linear_fc1 · 列切', '[h→h_ff] · GLU 时 stride=2 交错 [gate,up]'),
    mk(400, 208, 260, 'op', 'activation', '逐元素 · 本地 · 零通信'),
    mk(400, 260, 260, 'proj', 'linear_fc2 · 行切', '[h_ff→h] · input_is_parallel=True'),
    mk(400, 312, 260, 'g', 'g② all-reduce', '第 2 次集合通信 · SP 换 reduce-scatter'),
    mk(400, 364, 260, 'data', 'y [s,b,h]', '回到全量 · 喂下一层'),
  ];
  const chain = (arr, base) => {
    for (let i = 0; i < arr.length - 1; i++) {
      body.push(edge(arr[i], arr[i + 1], { nodes: arr, portFrom: arr[i].bottom, portTo: arr[i + 1].top, pulse: true, dur: 1.2, delay: base + i * 0.18, uid: UID, eid: `${base}${i}`, arrow: false }));
    }
  };
  chain(L, 0); chain(R, 1.0);

  // g① → MLP 支路（中央通道）
  const sPath = 'M 310 382 C 348 382, 356 360, 356 300 L 356 100 C 356 76, 372 70, 400 70';
  body.push(`<path class="dia-edge strong" d="${sPath}"/>`);
  body.push(pathPulse(sPath, { dur: 2.2, delay: 1.6 }));
  body.push(arrowHead(400, 70, 1, 0));
  body.push(`<rect x="325" y="229" width="60" height="15" fill="var(--paper-raised)"/>`);
  body.push(cap(355, 240, '进入 MLP 支路', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 残差旁路
  body.push(`<path class="dia-edge dash" d="M 60 70 C 28 84, 28 368, 60 382"/>`);
  body.push(`<path class="dia-edge dash" d="M 660 70 C 700 84, 700 330, 660 330"/>`);
  body.push(cap(40, 60, '+残差', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(694, 200, '+残差', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(cap(36, 424, '两个 g 点 = 5.1「每层两次 all-reduce」的全部集合通信；中间分片区段（激活、attention 本体）零通信', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(36, 444, 'bias 不切分、只在 g 之后加一次（先加再 all-reduce 会被放大 t 倍）；GQA：KV 组数 < t 时走复制分支', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 468, body, { label: 'Megatron TransformerLayer 的 TP 接线：norm 与 f 夹住列切-行切两条支路，每层两个 g 点集合通信，残差旁路' }).svg();
}

/* ============================================================
 * 6.1 §5（afterHeading）— 词表并行 embedding
 * ============================================================ */
function vocabEmb() {
  const UID = 'tr61v';
  const body = [];
  body.push(gradDefs(UID, [['r0', '#e9edf2', '#d9e1ea'], ['r1', '#f7edde', '#f0e1c8'], ['hot', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '词表并行 embedding：每个 token 只落在一个 rank，其余出 0，求和精确等于查表', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 56, w: 316, h: 190, label: 'rank 0 · 持词表行 [0, 8)' }));
  for (let i = 0; i < 8; i++) {
    const y = 92 + i * 17;
    body.push(cap(52, y + 10, `${i}`, { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
    body.push(`<rect x="76" y="${y}" width="196" height="13" rx="3" fill="#eef1f4" stroke="#aebcd2" stroke-width="0.8"/>`);
  }
  body.push(cap(52, 234, 'token 12 越界 → 掩码置 0，本 rank 贡献 0', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 368, y: 56, w: 316, h: 190, label: 'rank 1 · 持词表行 [8, 16)' }));
  for (let i = 0; i < 8; i++) {
    const y = 92 + i * 17, hot = i === 4;
    body.push(cap(384, y + 10, `${8 + i}`, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)', weight: hot ? 650 : undefined }));
    body.push(`<rect x="408" y="${y}" width="196" height="13" rx="3" fill="${hot ? `url(#${UID}-hot)` : '#f7edde'}" stroke="${hot ? '#a83228' : '#cbb98d'}" stroke-width="0.8"/>`);
    if (hot) body.push(cap(610, y + 10, '← token 12', { size: 8, color: 'var(--seal-deep)', weight: 650 }));
  }
  body.push(cap(384, 234, 'token 12 → 本地索引 12−8=4 → 查 Emb_1(4)', { size: 8.5, color: 'var(--ink-soft)' }));

  // 求和流
  body.push(gradCard(UID, 'r0', 36, 268, 150, 44, '#9fb0c6', 8));
  cardText(body, 52, 288, 'rank 0 输出', '0（掩码）', 10, 9);
  body.push(cap(198, 296, '+', { size: 15, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'r1', 210, 268, 150, 44, '#cbb98d', 8));
  cardText(body, 226, 288, 'rank 1 输出', 'Emb(12)', 10, 9);
  body.push(gradCard(UID, 'hot', 400, 268, 120, 44, '#a83228', 8));
  cardText(body, 416, 288, 'g：求和', 'all-reduce', 10.5, 8.5, 'var(--paper-raised)');
  body.push(gradCard(UID, 'ok', 550, 268, 134, 44, '#a9bfa9', 8));
  cardText(body, 566, 288, 'Emb(12)', '精确，非近似', 11, 8.5);
  body.push(edge([360, 290], [400, 290], { pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 's1', arrow: false }));
  body.push(arrowHead(400, 290, 1, 0));
  body.push(edge([520, 290], [550, 290], { pulse: true, dur: 1.1, delay: 0.6, uid: UID, eid: 's2', arrow: false }));
  body.push(arrowHead(550, 290, 1, 0));

  body.push(cap(36, 336, '梯度侧对称：只有拥有该 token 行的 rank 收到非零行梯度，分片所有权与梯度归属天然一致', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<rect x="36" y="350" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 367, 'deterministic_mode 走张量索引 weight[masked_input]（反向确定性累加）；默认 F.embedding 反向非确定性', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 388, body, { label: '词表并行 embedding：词表 16 两路切分，token 12 只落在 rank 1 的 [8,16) 区间，其余 rank 掩码出 0，all-reduce 求和精确等于查表' }).svg();
}

/* ============================================================
 * 6.1 §7（afterHeading）— 三条 RNG 流
 * ============================================================ */
function rngStreams() {
  const UID = 'tr61g';
  const body = [];
  body.push(gradDefs(UID, [['seed', '#f7edde', '#f0e1c8'], ['def', '#ecf2ec', '#dfe9df'], ['mp', '#e9edf2', '#d9e1ea'], ['ep', '#f0f0f4', '#e4e4ea'], ['use', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '三条 RNG 流各抽各的数：DP 副本同值、TP 分片互异、默认流不被污染', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'seed', 36, 120, 150, 80, '#cbb98d'));
  body.push(cap(52, 150, '用户 seed s₀', { size: 12, weight: 650 }));
  body.push(cap(52, 172, '例：1234', { mono: true, size: 11, color: 'var(--ink-soft)' }));
  body.push(cap(52, 190, '三条流共同起点', { size: 8.5, color: 'var(--ink-faint)' }));

  const rows = [
    ['def', 64, '默认流', 's_dp = s₀ = 1234', '残差侧全量 dropout', '掩码组内一致'],
    ['mp', 144, 'model-parallel 流', 's_tp = s₀ + 2718 + i_tp', 'TP 分片初始化 / dropout', 'rank0→3952 · rank1→3953'],
    ['ep', 224, 'expert 流', 's_ep = s₀+1024+100·i_ep+i_etp', 'EP / expert-TP 分片', '与另两条流错开'],
  ];
  rows.forEach(([g, y, t, s, ut, us], i) => {
    body.push(gradCard(UID, g, 230, y, 210, 56, '#aebcd2', 8));
    cardText(body, 246, y + 24, t, s, 10.5, 8.5, 'var(--ink)', true);
    body.push(gradCard(UID, 'use', 470, y, 214, 56, '#cbb98d', 8));
    cardText(body, 486, y + 24, ut, us, 10, 8.5);
    body.push(edge([186, 160], [230, y + 28], { pulse: true, dur: 1.3, delay: i * 0.3, uid: UID, eid: `s${i}`, arrow: false }));
    body.push(arrowHead(230, y + 28, 1, 0));
    body.push(edge([440, y + 28], [470, y + 28], { pulse: true, dur: 1.1, delay: 0.9 + i * 0.2, uid: UID, eid: `u${i}`, arrow: false }));
    body.push(arrowHead(470, y + 28, 1, 0));
  });

  body.push(`<rect x="36" y="296" width="648" height="28" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(48, 314, 'fork()：save 默认流 → set 分片流 → 抽数 → restore 默认流（初始化不污染默认流）', { mono: true, size: 9.5, weight: 650 }));
  body.push(cap(36, 344, '2718 与 1024 是让三条流错开的任意常数（源码注释 "2718 is just for fun"）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(`<rect x="36" y="356" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 373, 'CPU 路径先造全量再切（与 t 无关）；GPU 路径各分片独立抽数（拼合矩阵随 t 变）——use_cpu_initialization 切换', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 396, body, { label: '三条 RNG 流：默认流 s_dp=s₀，model-parallel 流 s_tp=s₀+2718+i_tp（1234→3952/3953），expert 流 s_ep=s₀+1024+100i_ep+i_etp；fork 保护默认流' }).svg();
}

/* ============================================================
 * 6.2 §1（block 0）— 16 rank 排布网格
 * ============================================================ */
function rankGrid() {
  const UID = 'tr62a';
  const body = [];
  body.push(gradDefs(UID, [['cell', '#e9edf2', '#d9e1ea'], ['node', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'W=16、t=2、d=2、p=4：r = i_tp + 2·i_dp + 4·i_pp（最左维 stride 最小）', { size: 12, color: 'var(--ink-soft)' }));

  const CWd = 40, GAP = 4, GROUP_GAP = 26, X0 = 130, Y0 = 96, ROW_GAP = 22;
  const cellX = (g, t) => X0 + g * (2 * (CWd + GAP) + GROUP_GAP) + t * (CWd + GAP);

  // 节点域（rank 连续分配，每节点 8 卡）
  body.push(`<rect x="122" y="90" width="216" height="120" rx="10" fill="url(#${UID}-node)" stroke="#cbb98d" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(`<rect x="350" y="90" width="216" height="120" rx="10" fill="url(#${UID}-node)" stroke="#cbb98d" stroke-width="1" stroke-dasharray="4 4"/>`);
  body.push(cap(230, 221, '节点 0（rank 0–7）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(458, 221, '节点 1（rank 8–15）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  for (let g = 0; g < 4; g++) body.push(cap(cellX(g, 0) + 30, 84, `i_pp=${g}`, { mono: true, size: 9, anchor: 'start', color: 'var(--ink-faint)' }));
  for (let d = 0; d < 2; d++) {
    body.push(cap(X0 - 14, Y0 + d * (CWd + ROW_GAP) + CWd / 2 + 4, `i_dp=${d}`, { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
    for (let g = 0; g < 4; g++) {
      for (let t = 0; t < 2; t++) {
        const r = t + 2 * d + 4 * g;
        const x = cellX(g, t), y = Y0 + d * (CWd + ROW_GAP);
        body.push(`<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${CWd}" height="${CWd}" rx="8" fill="url(#${UID}-cell)" stroke="#9fb0c6" stroke-width="1"/></g>`);
        body.push(cap(x + CWd / 2, y + CWd / 2 + 5, `${r}`, { mono: true, size: 13, anchor: 'middle', weight: 650 }));
      }
      const bx1 = cellX(g, 0), bx2 = cellX(g, 1) + CWd, by = Y0 + 2 * (CWd + ROW_GAP) + 4;
      body.push(`<path class="sig-cell" style="--i:${(0.3 + g * 0.2).toFixed(1)}" d="M ${bx1} ${by} V ${by + 8} H ${bx2} V ${by}" fill="none" stroke="var(--seal-deep)" stroke-width="1.4"/>`);
    }
  }
  body.push(cap(X0 - 14, Y0 + 2 * (CWd + ROW_GAP) + 16, 'TP 组', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));

  // PP 组弧线（顶部，{0,4,8,12}）；左端左移 12px，避开 i_pp=0 表头（x160 起）
  const pts = [0, 1, 2, 3].map((g) => cellX(g, 0) + CWd / 2);
  const arcL = pts[0] - 12;
  body.push(`<path class="sig-dashflow" d="M ${arcL} 88 C ${arcL} 50, ${pts[3]} 50, ${pts[3]} 88" fill="none" stroke="rgb(24 27 32 / 0.45)" stroke-width="1.4"/>`);
  body.push(cap((arcL + pts[3]) / 2, 44, 'PP 组 {0,4,8,12}（stride 4，跨节点）', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-soft)' }));

  // DP 组竖直连线（g=0,t=0 上下两格）
  body.push(`<path class="sig-dashflow" d="M ${cellX(0, 0) + CWd / 2} ${Y0 + CWd} V ${Y0 + CWd + ROW_GAP}" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(cap(cellX(0, 0) + CWd / 2 + 10, Y0 + CWd + ROW_GAP / 2 + 4, 'DP 组 {0,2}（stride 2）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 258, 'TP 每层两次 all-reduce、通信最频 → stride 1，整组收进同节点 NVLink 域；PP 只传边界激活 → stride 最大、跨节点', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 278, 'order 参数可重排（如 "tp-pp-dp"），进程组树整体重算；EP 不进这张 dense 网格，由 expert 侧 generator 另建', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 296, body, { label: 'Megatron 16 rank 排布：i_dp × i_pp 网格，TP 组 stride 1 落节点内、DP 组 stride 2、PP 组 stride 4 跨节点' }).svg();
}

/* ============================================================
 * 6.2 §2（block 1）— 一次 train step 的通信时序
 * ============================================================ */
function trainStep() {
  const UID = 'tr62s';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '一次 train step 的通信时序（p>1 非交错 1F1B，dist-opt 开，overlap 开）', { size: 12, color: 'var(--ink-soft)' }));

  // 时间轴分段
  const spans = [[36, 160, 'warm', 'warmup'], [160, 430, 'cool', 'steady 1F1B'], [430, 510, 'warm', 'cooldown'], [510, 590, 'ok', 'finish RS'], [590, 684, 'seal', 'optimizer.step']];
  body.push(`<line class="dia-edge strong" x1="36" y1="76" x2="684" y2="76"/>`);
  spans.forEach(([x1, x2, g, lab]) => {
    body.push(`<rect x="${x1}" y="64" width="${x2 - x1}" height="12" rx="6" fill="url(#${UID}-${g})" stroke="#c6c0af" stroke-width="0.6"/>`);
    body.push(cap((x1 + x2) / 2, 58, lab, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  const line = (x, y, t, c = 'var(--ink-soft)', s = 8.5) => body.push(cap(x, y, t, { size: s, color: c }));
  body.push(gradCard(UID, 'panel', 36, 96, 150, 130, '#cbb98d', 8));
  body.push(cap(50, 118, 'warmup', { size: 10.5, weight: 650 }));
  line(50, 136, '前 p−1 个 micro-batch'); line(50, 152, '只前向：'); line(50, 166, 'recv_forward →'); line(50, 180, 'forward_step →'); line(50, 194, 'send_forward');
  line(50, 212, '层内通信：TP ×2/层', 'var(--seal-deep)');

  body.push(gradCard(UID, 'panel', 200, 96, 270, 130, '#cbb98d', 8));
  body.push(cap(214, 118, 'steady（1F1B 交替）', { size: 10.5, weight: 650 }));
  line(214, 136, '每步一个前向 + 一个反向'); line(214, 152, 'send_forward_recv_backward（p2p）');
  line(214, 168, '反向：wgrad 累加进 main_grad 缓冲'); line(214, 184, 'bucket 就绪 → 异步 reduce-scatter', 'var(--seal-deep)');
  line(214, 198, '与后续反向计算重叠'); line(214, 214, 'no_sync 中段禁同步，末个放行');

  body.push(gradCard(UID, 'panel', 484, 96, 200, 130, '#cbb98d', 8));
  body.push(cap(498, 118, 'cooldown + 收尾', { size: 10.5, weight: 650 }));
  line(498, 136, '排空剩余反向'); line(498, 152, 'finish_grad_sync：'); line(498, 166, '全部 bucket RS 收尾');
  line(498, 184, 'tied embedding wgrad'); line(498, 198, '在 embedding group 归约'); line(498, 212, '（PP 首末 stage）');

  // optimizer.step 五段
  body.push(cap(36, 246, 'optimizer.step 五段：', { size: 10, color: 'var(--ink-soft)' }));
  const steps = [['prepare_grads', 'fp32 主梯度·unscale·NaN'], ['clip_grad_norm', '全局范数裁剪'], ['内层 step', '只更新本 rank 分片'], ['写回参数缓冲', 'fp32→bf16 本区间'], ['start_param_sync', 'all-gather·重叠下步前向']];
  steps.forEach(([t, s], i) => {
    const x = 36 + i * 132;
    body.push(gradCard(UID, i === 4 ? 'cool' : 'panel', x, 256, 120, 44, '#cbb98d', 7));
    body.push(cap(x + 8, 274, t, { mono: true, size: 8.5, weight: 650 }));
    body.push(cap(x + 8, 290, s, { size: 7.5, color: 'var(--ink-faint)' }));
    if (i < 4) { body.push(edge([x + 120, 278], [x + 132, 278], { pulse: true, dur: 1.0, delay: 0.4 + i * 0.25, uid: UID, eid: `o${i}`, arrow: false })); body.push(arrowHead(x + 132, 278, 1, 0)); }
  });

  body.push(`<rect x="36" y="318" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 335, 'DP 域只有两项通信：梯度 reduce-scatter（≈N）+ 参数 all-gather（≈N）≈ 2N 元素——与 DDP all-reduce 及 ZeRO-1 同量', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 360, body, { label: 'train step 通信时序：warmup 只前向、steady 1F1B 交替并异步 reduce-scatter、cooldown 排空，optimizer.step 五段以 all-gather 收尾' }).svg();
}

/* ============================================================
 * 6.2 §4（afterHeading）— Distributed Optimizer 分片与五段
 * ============================================================ */
function distOpt() {
  const UID = 'tr62d';
  const body = [];
  body.push(gradDefs(UID, [['b0', '#f7edde', '#f0e1c8'], ['b1', '#e9edf2', '#d9e1ea'], ['b2', '#ecf2ec', '#dfe9df'], ['b3', '#f0f0f4', '#e4e4ea'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Distributed Optimizer：梯度缓冲按连续区间分片，每 rank 只更新自己那段', { size: 12, color: 'var(--ink-soft)' }));

  // 16 元素缓冲，4 rank 各 4 个
  const owners = ['b0', 'b1', 'b2', 'b3'];
  for (let i = 0; i < 16; i++) {
    const x = 36 + i * 40, g = owners[Math.floor(i / 4)];
    body.push(`<rect x="${x}" y="64" width="38" height="32" rx="4" fill="url(#${UID}-${g})" stroke="#aebcd2" stroke-width="0.8"/>`);
    body.push(cap(x + 19, 84, `${i}`, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  for (let r = 0; r < 4; r++) body.push(cap(36 + r * 160 + 79, 58, `rank ${r} [${r * 4}:${r * 4 + 4}]`, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(`<path class="dia-edge" d="M 156 100 V 108 H 314 V 100" stroke="var(--seal-deep)"/>`);
  body.push(cap(235, 122, '一个参数可跨两个 rank——切分不尊重参数边界', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 五段
  body.push(cap(36, 140, '一个 step 五段：', { size: 10, color: 'var(--ink-soft)' }));
  const stages = [['梯度缓冲+分片映射', 'padding 到 d 倍数·均分'], ['per-bucket RS', 'bucket 就绪即异步'], ['本区间归约完毕', '区间外作废'], ['fp32 分片更新', 'master+m+v 仅 12N/d'], ['写回 bf16 + AG', '参数缓冲 all-gather']];
  stages.forEach(([t, s], i) => {
    const x = 36 + i * 132;
    body.push(gradCard(UID, i === 3 ? 'seal' : 'panel', x, 148, 120, 56, i === 3 ? '#a83228' : '#cbb98d', 7));
    const white = i === 3;
    body.push(cap(x + 8, 170, t, { size: 9, weight: 650, color: white ? 'var(--paper-raised)' : 'var(--ink)' }));
    body.push(cap(x + 8, 188, s, { size: 7.5, color: white ? 'var(--paper-raised)' : 'var(--ink-faint)' }));
    if (i < 4) { body.push(edge([x + 120, 176], [x + 132, 176], { pulse: true, dur: 1.0, delay: 0.3 + i * 0.25, uid: UID, eid: `s${i}`, arrow: false })); body.push(arrowHead(x + 132, 176, 1, 0)); }
  });

  // 显存对比条
  body.push(cap(36, 228, '每参数模型状态字节（bf16 参数 + fp32 梯度，d=64）：', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(150, 251, '非分布式 18', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="240" width="324" height="14" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(492, 251, '2304 亿字节', { mono: true, size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(150, 275, 'dist-opt 6.19', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="264" width="111" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(279, 275, '792 亿字节', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '条长 ∝ bytes/参数（同一尺度：18 vs 6+12/64≈6.19）；实例 128 亿参数', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="308" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 325, '通信命题：梯度 RS ≈N + 参数 AG ≈N ≈ 2N 元素/rank/step——ring all-reduce 本就是 RS+AG，dist-opt 只是落在两个本就要发生的事件上', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 348, body, { label: 'Distributed Optimizer：16 元素梯度缓冲按连续区间分给 4 个 rank（可切断参数），五段数据流，显存 18 对 6.19 bytes/参数（2304 对 792 亿字节）' }).svg();
}

/* ============================================================
 * 6.3 §1（block 0）— Megatron 家族关系
 * ============================================================ */
function megatronFamily() {
  const UID = 'tr63a';
  const body = [];
  body.push(gradDefs(UID, [['core', '#f7edde', '#f0e1c8'], ['wrap', '#f0f0f4', '#e4e4ea'], ['bridge', '#e9edf2', '#d9e1ea'], ['hf', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'Megatron 家族三层分工：Core 是可组合库，NeMo / Megatron-LM 是两侧封装，Bridge 桥接 HF 生态', { size: 12, color: 'var(--ink-soft)' }));

  const ctr = (g, x, y, w, h, stroke, title, sub, ts, ss) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke));
    body.push(cap(x + w / 2, y + h / 2 - 4, title, { size: ts, anchor: 'middle', weight: 650 }));
    body.push(cap(x + w / 2, y + h / 2 + 14, sub, { size: ss, anchor: 'middle', color: 'var(--ink-faint)' }));
  };
  ctr('core', 280, 140, 180, 64, '#cbb98d', 'Megatron-Core', '库：5D 并行+dist-opt+dist-ckpt', 12.5, 8);
  ctr('wrap', 44, 64, 176, 56, '#b6b6c4', 'NeMo', '框架层：recipe/数据/评测/导出', 13, 8);
  ctr('wrap', 44, 196, 176, 56, '#b6b6c4', 'Megatron-LM', '参考实现：Core + 预配置脚本', 12.5, 8);
  ctr('bridge', 520, 56, 160, 56, '#9fb0c6', 'Megatron-Bridge', '双向 checkpoint 转换', 11, 8);
  ctr('hf', 520, 204, 160, 56, '#a9bfa9', 'HF 生态', '模型定义 / 权重格式', 13, 8);

  body.push(edge([220, 92], [280, 172], { pulse: true, dur: 1.8, delay: 0.2, uid: UID, eid: 0, arrow: false }));
  body.push(arrowHead(280, 172, 1, 0));
  body.push(edge([220, 224], [280, 172], { pulse: true, dur: 1.8, delay: 0.5, uid: UID, eid: 1, arrow: false }));
  body.push(arrowHead(280, 172, 1, 0));
  body.push(edge([520, 84], [370, 140], { pulse: true, dur: 1.8, delay: 0.8, uid: UID, eid: 2, arrow: false }));
  body.push(arrowHead(370, 140, 0, 1));
  body.push(edge([600, 112], [600, 204], { pulse: true, dur: 1.6, delay: 0.4, uid: UID, eid: 3, arrow: false }));
  body.push(edge([600, 204], [600, 112], { pulse: true, dur: 1.6, delay: 1.0, uid: UID, eid: 4, arrow: false }));
  body.push(cap(700, 168, '双向转换', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(cap(36, 296, '典型用法：HF 开放权重 → Bridge → Core 大规模继续训练/微调 → 转回 HF 发布；日常打交道最多的是 Core 库接口与 LM 参考脚本', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(36, 316, '组织变动（2026-11 核实）：NVIDIA/NeMo 301 重定向至 NVIDIA-NeMo/Speech；Bridge 等拆为 NVIDIA-NeMo 组织下独立库', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 332, body, { label: 'Megatron 家族：NeMo 与 Megatron-LM 汇入 Megatron-Core，Bridge 双向桥接 HF 生态' }).svg();
}

/* ============================================================
 * 6.3 §2（afterHeading）— 两栈单卡显存对比
 * ============================================================ */
function stackMemory() {
  const UID = 'tr63m';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['cool', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '同样 64 卡、64B 模型，两栈单卡模型状态显存：dist-opt 268 GB vs FSDP2 16 GB', { size: 12, color: 'var(--ink-soft)' }));

  // 80 GB 容量参考线（unit 1.9 px/GB，bar 起点 x170）
  body.push(`<path class="dia-edge dash" d="M 322 60 V 210" stroke="var(--seal-deep)"/>`);
  body.push(cap(322, 54, '80 GB 单卡容量', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(160, 100, 'Megatron dist-opt', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="170" y="86" width="509" height="22" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(676, 102, '268 GB', { mono: true, size: 10, anchor: 'end', color: 'var(--paper-raised)', weight: 650 }));
  body.push(cap(170, 124, '(4+12/64)×640亿 = 2680亿', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(430, 80, '超出 80 GB 单卡容量', { size: 8.5, color: 'var(--seal-deep)', weight: 650 }));

  body.push(cap(160, 166, 'TorchTitan FSDP2', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="170" y="152" width="30" height="22" rx="4" fill="url(#${UID}-cool)" stroke="#9fb0c6" stroke-width="0.8"/>`);
  body.push(cap(208, 168, '16 GB', { mono: true, size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(170, 190, '16×640/64 = 160亿', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 216, 316, 64, '#cbb98d', 8));
  body.push(cap(52, 238, 'dist-opt（ZeRO-1 族）', { size: 10, weight: 650 }));
  body.push(cap(52, 256, '优化器状态 ÷d；参数+梯度缓冲全量常驻', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 272, '通信 ≈2N 元素/step', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'panel', 368, 216, 316, 64, '#cbb98d', 8));
  body.push(cap(384, 238, 'FSDP2（ZeRO-3 语义）', { size: 10, weight: 650 }));
  body.push(cap(384, 256, '参数+梯度+优化器状态全 ÷d（用时 gather）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 272, '通信到 3N 上限（1.5×）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(`<rect x="36" y="296" width="648" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(48, 313, 'Megatron 的显存杠杆在模型并行维（TP/PP/EP 先切参数与激活），DP 域只摊薄优化器状态——所以停在 ZeRO-1 族', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 340, '条长按同一尺度 ∝ GB；练习 1 用 70B 模型重算', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 356, body, { label: '两栈单卡模型状态显存对比：dist-opt 268 GB 超出 80 GB 单卡容量，FSDP2 16 GB；条长同尺度正比于 GB' }).svg();
}

/* ============================================================
 * 6.3 §5（block 1）— 训练栈 ↔ 推理栈接口
 * ============================================================ */
function trainInferLoop() {
  const UID = 'tr63b';
  const body = [];
  body.push(gradDefs(UID, [['actor', '#f7edde', '#f0e1c8'], ['roll', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 28, 'RL 场景的两栈常态组合：训练栈产出与消费 checkpoint；rollout 引擎内部机制见 inference 维度', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 52, w: 292, h: 200, label: '训练栈（本章各栈）' }));
  body.push(gradCard(UID, 'actor', 60, 108, 244, 64, '#cbb98d'));
  body.push(cap(182, 134, 'actor 训练引擎', { size: 12.5, anchor: 'middle', weight: 650 }));
  body.push(cap(182, 154, 'forward / backward / optimizer', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(182, 200, '产出与消费 checkpoint', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(182, 218, 'Megatron-Core / TorchTitan / DeepSpeed …', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(zone({ x: 400, y: 52, w: 292, h: 200, label: '推理栈', tone: 'seal' }));
  body.push(gradCard(UID, 'roll', 424, 108, 244, 64, '#9fb0c6'));
  body.push(cap(546, 134, 'rollout 引擎（vLLM 等）', { size: 12, anchor: 'middle', weight: 650 }));
  body.push(cap(546, 154, '批量采样生成', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(546, 200, 'continuous batching / PagedAttention', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(546, 218, '内部机制见 inference 维度，只链接', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  const up = 'M 182 108 C 182 70, 546 70, 546 108';
  body.push(`<path class="dia-edge strong" d="${up}" stroke="var(--seal-deep)"/>`);
  body.push(pathPulse(up, { dur: 2.2, delay: 0.3 }));
  body.push(arrowHead(546, 108, 0, 1));
  body.push(cap(364, 44, '权重同步（每 iteration 广播一次，成本见 8.5）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: 650 }));

  const ret = 'M 660 172 C 660 246, 640 258, 560 258 L 160 258 C 80 258, 60 246, 60 172';
  body.push(`<path class="dia-edge" d="${ret}"/>`);
  body.push(pathPulse(ret, { dur: 2.2, delay: 1.1 }));
  body.push(arrowHead(60, 172, 0, -1));
  body.push(cap(364, 272, 'prompts + 经验数据（rollout 产出）', { size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));

  body.push(cap(36, 292, '训练侧要关心的只是每 iteration 的权重广播成本；训练段与 rollout 段分开选型是后训练系统设计的常态组合', { size: 10.5, color: 'var(--ink-soft)' }));

  return scene(720, 310, body, { label: '训练栈与推理栈接口：权重每 iteration 广播上行，prompts 与经验数据下行成环' }).svg();
}

/* ============================================================
 * 6.3 §6（afterHeading）— 选型决策映射
 * ============================================================ */
function stackDecision() {
  const UID = 'tr63d';
  const body = [];
  body.push(gradDefs(UID, [['axis', '#fbf7ef', '#f4ecdd'], ['meg', '#f7edde', '#f0e1c8'], ['tt', '#e9edf2', '#d9e1ea'], ['ds', '#ecf2ec', '#dfe9df'], ['olmo', '#f0f0f4', '#e4e4ea'], ['rl', '#f9eeea', '#f1d8cf']]));

  body.push(cap(36, 28, '选栈：先算显存与通信，再映射到代码——场景 × 首选栈', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'axis', 36, 56, 190, 288, '#cbb98d'));
  body.push(cap(52, 80, '三个决策轴', { size: 11, weight: 650 }));
  body.push(cap(52, 106, '模型规模', { size: 9.5, weight: 650, color: 'var(--ink-soft)' }));
  body.push(cap(52, 122, '≥70B？卡少模型大？', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 150, '并行需求', { size: 9.5, weight: 650, color: 'var(--ink-soft)' }));
  body.push(cap(52, 166, 'TP/PP/EP 全家？ZeRO-3？卸载？', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 194, '团队栈', { size: 9.5, weight: 650, color: 'var(--ink-soft)' }));
  body.push(cap(52, 210, 'NVIDIA 运维？PyTorch 原生？', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 224, '研究复现？', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(52, 262, '先算显存与通信', { size: 8.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(52, 278, '计算见 4.4 / 5.5', { size: 8, color: 'var(--ink-faint)' }));

  const rows = [
    ['从零预训练 ≥70B，TP/PP/EP 全家 + 成熟调度', 'Megatron-Core', '或经 NeMo / Bridge', 'meg'],
    ['HF 开放权重进 Megatron 继续训练', 'Megatron-Bridge', '', 'meg'],
    ['PyTorch 原生、小内核可改、ZeRO-3 分片', 'TorchTitan', '', 'tt'],
    ['卡少模型大、需 CPU/NVMe 卸载', 'DeepSpeed', 'Offload / Infinity', 'ds'],
    ['全开放复现与训练研究', 'OLMo-core', '', 'olmo'],
    ['后训练 SFT/DPO，中小规模', 'TRL', '', 'rl'],
    ['后训练大规模 RL（PPO/GRPO）', 'veRL / OpenRLHF', '', 'rl'],
  ];
  const strokeOf = { meg: '#cbb98d', tt: '#9fb0c6', ds: '#a9bfa9', olmo: '#b6b6c4', rl: '#cf9d92' };
  rows.forEach(([sc, stack, sub, g], i) => {
    const y = 64 + i * 40;
    body.push(cap(246, y + 18, sc, { size: 8.5, color: 'var(--ink-soft)' }));
    body.push(cap(498, y + 18, '→', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
    body.push(gradCard(UID, g, 510, y, 174, 28, strokeOf[g], 7));
    body.push(cap(597, y + (sub ? 13 : 18), stack, { size: 9.5, anchor: 'middle', weight: 650 }));
    if (sub) body.push(cap(597, y + 24, sub, { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 364, '本表不决定模型结构选型（models 维度）与数据配方（7.2）——栈只承接这两件事定完后的工程映射', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: '训练栈选型决策：三个决策轴（模型规模/并行需求/团队栈）与七个场景到首选栈的映射' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', replacesBlock: 0, title: 'megatron/core 三层代码地图', svg: repoMap },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', afterHeading: /^## 2\. /, title: 'f/g 互为镜像：前向直通反向求和', svg: fgMirror },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', afterHeading: /^## 3\. /, title: '列切小数字：权重按输出列切，前向零通信', svg: colSplit },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', afterHeading: /^## 4\. /, title: '行切小数字：部分积求和，bias 只加一次', svg: rowSplit },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', replacesBlock: 1, title: 'TransformerLayer 的 TP 接线讲解', svg: megatronLayer },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', afterHeading: /^## 5\. /, title: '词表并行 embedding：求和精确等于查表', svg: vocabEmb },
  { dim: 'training', slug: '06-megatron-and-stacks/01-megatron-architecture', afterHeading: /^## 7\. /, title: '三条 RNG 流：DP 同值 / TP 互异 / 默认流不污染', svg: rngStreams },
  { dim: 'training', slug: '06-megatron-and-stacks/02-megatron-runtime', replacesBlock: 0, title: '16 rank 排布：三族组的 stride', svg: rankGrid },
  { dim: 'training', slug: '06-megatron-and-stacks/02-megatron-runtime', replacesBlock: 1, title: '一次 train step 的通信时序', svg: trainStep },
  { dim: 'training', slug: '06-megatron-and-stacks/02-megatron-runtime', afterHeading: /^## 4\. /, title: 'Distributed Optimizer：缓冲分片五段 + 显存对比', svg: distOpt },
  { dim: 'training', slug: '06-megatron-and-stacks/03-modern-training-stacks', replacesBlock: 0, title: 'Megatron 家族：Core / NeMo / Bridge', svg: megatronFamily },
  { dim: 'training', slug: '06-megatron-and-stacks/03-modern-training-stacks', afterHeading: /^## 2\. /, title: '两栈单卡显存：dist-opt 268 GB vs FSDP2 16 GB', svg: stackMemory },
  { dim: 'training', slug: '06-megatron-and-stacks/03-modern-training-stacks', replacesBlock: 1, title: '训练栈 ↔ 推理栈：权重上行数据下行成环', svg: trainInferLoop },
  { dim: 'training', slug: '06-megatron-and-stacks/03-modern-training-stacks', afterHeading: /^## 6\. /, title: '选型决策：三轴 × 七场景到首选栈', svg: stackDecision },
];
