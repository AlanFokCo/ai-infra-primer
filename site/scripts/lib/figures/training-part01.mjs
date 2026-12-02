// training Part 1（01-autograd-and-backprop）场景图：替换各章无语言围栏 ASCII 块 + 无图主要节补图
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + 软阴影 + 缓动脉冲 + 设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 CSS 给静态终态。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径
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

// 渐变卡 + 居中标题/副标（标题宽度作者手算，保证不出卡）
const card = (UID, g, x, y, w, h, stroke, title, sub, { tsize = 12, mono = true, tcolor, ssize = 9, scolor } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${sub ? y + h / 2 - 3 : y + h / 2 + 4}" text-anchor="middle" font-size="${tsize}"${tcolor ? ` style="fill:${tcolor}" fill="${tcolor}"` : ''}>${title}</text>`);
  if (sub) out.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="${ssize}"${scolor ? ` style="fill:${scolor}" fill="${scolor}"` : ''}>${sub}</text>`);
  return out.join('');
};

// 左名 / 右值 双栏扫读行卡
const rowCard = (UID, g, x, y, w, h, stroke, name, sub, value, vsub, { hot = false, vsize = 12 } = {}) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 14}" y="${y + 21}" font-size="12.5">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub dia-mono" x="${x + 14}" y="${y + 38}" font-size="9">${sub}</text>`);
  out.push(`<text class="dia-mono" x="${x + w - 14}" y="${y + 21}" text-anchor="end" font-size="${vsize}"${hot ? ' style="fill:var(--seal-deep)" fill="var(--seal-deep)" font-weight="650"' : ''}>${value}</text>`);
  if (vsub) out.push(`<text class="dia-sub dia-mono" x="${x + w - 14}" y="${y + 38}" text-anchor="end" font-size="8.5">${vsub}</text>`);
  return out.join('');
};

// 设计化 callout 条（取代密集 monospace dump）
const callout = (x, y, w, text, { tone = 'seal', size = 10 } = {}) => {
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  return `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>` +
    cap(x + 12, y + 17, text, { size, color });
};

/* ============================================================
 * 1.1 §2（block 0）— 双层 MLP 计算图：前向数据流 × 反向梯度流
 * ============================================================ */
function computationGraph() {
  const UID = 't1a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 26, '一张图两条流：前向把输入算成损失，反向把损失的梯度逐层送回去', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 44, '节点 = 一次算子调用，边 = tensor；反向每步只调该算子的闭式 vjp，Jacobian 不物化', { size: 10 }));

  /* 左：前向 lane */
  body.push(zone({ x: 36, y: 58, w: 300, h: 340, label: '前向：数据从输入流向损失' }));
  const fwd = [
    ['x', 'x', '[B,T,d1]', 84, 'warm'],
    ['h1', 'h1 = x·W₁', '[B,T,d2]', 152, 'warm'],
    ['h2', 'h2 = h1·W₂', '[B,T,d3]', 220, 'warm'],
    ['y', 'y = h2 + b', '[B,T,d3]', 288, 'warm'],
    ['L', 'L = mean(y²)', '标量', 356, 'seal'],
  ];
  const fn = {};
  fwd.forEach(([id, title, sub, y, g], i) => {
    const h = id === 'L' ? 36 : 40;
    body.push(card(UID, g, 70, y, 150, h, g === 'seal' ? '#a83228' : '#cbb98d', title, sub, { tsize: 12.5, tcolor: g === 'seal' ? 'var(--paper-raised)' : undefined, ssize: 9.5, scolor: g === 'seal' ? 'var(--paper-raised)' : undefined }));
    fn[id] = node({ id, x: 70, y, w: 150, h });
    nodes.push(fn[id]);
    if (i > 0) body.push(edge(fn[fwd[i - 1][0]], fn[id], { nodes, portFrom: fn[fwd[i - 1][0]].bottom, portTo: fn[id].top, pulse: true, dur: 1.2, delay: (i - 1) * 0.3, uid: UID, eid: `f${i}` }));
  });
  // 参数芯片：静态直线喂入节点右缘
  [['W₁ [d1,d2]', 160, 'h1'], ['W₂ [d2,d3]', 228, 'h2'], ['b [d3]', 296, 'y']].forEach(([label, y, target], i) => {
    body.push(card(UID, 'chip', 240, y, 86, 24, '#c6c0af', label, null, { tsize: 9.5 }));
    body.push(`<line class="dia-edge" x1="240" y1="${y + 12}" x2="222" y2="${y + 12}"/>`);
    body.push(arrowHead(222, y + 12, -1, 0));
  });
  body.push(cap(283, 340, '参数边', { size: 9, anchor: 'middle' }));

  /* 右：反向 lane */
  body.push(zone({ x: 376, y: 58, w: 308, h: 340, label: '反向：梯度从损失流回输入' }));
  const bwd = [
    ['bx', 'dL/dx', 'dL/dh1·W₁ᵀ → [B,T,d1]', 152],
    ['bh1', 'dL/dh1', 'dL/dh2·W₂ᵀ → [B,T,d2]', 220],
    ['bh2', 'dL/dh2', '[B,T,d3]', 288],
  ];
  const bn = {};
  bwd.forEach(([id, title, sub, y]) => {
    body.push(card(UID, 'cool', 430, y, 170, 40, '#aebcd2', title, sub, { tsize: 12.5, ssize: 9 }));
    bn[id] = node({ id, x: 430, y, w: 170, h: 40 });
    nodes.push(bn[id]);
  });
  body.push(card(UID, 'seal', 430, 356, 170, 36, '#a83228', '种子 dL/dL = 1', null, { tsize: 12, tcolor: 'var(--paper-raised)' }));
  bn.seed = node({ id: 'seed', x: 430, y: 356, w: 170, h: 36 });
  nodes.push(bn.seed);
  body.push(edge(fn.L, bn.seed, { nodes, pulse: true, dur: 1.4, delay: 1.3, uid: UID, eid: 's', strong: true }));
  body.push(edge(bn.seed, bn.bh2, { nodes, portFrom: bn.seed.top, portTo: bn.bh2.bottom, pulse: true, dur: 1.2, delay: 1.6, uid: UID, eid: 'b0' }));
  body.push(edge(bn.bh2, bn.bh1, { nodes, portFrom: bn.bh2.top, portTo: bn.bh1.bottom, pulse: true, dur: 1.2, delay: 1.95, uid: UID, eid: 'b1' }));
  body.push(edge(bn.bh1, bn.bx, { nodes, portFrom: bn.bh1.top, portTo: bn.bx.bottom, pulse: true, dur: 1.2, delay: 2.3, uid: UID, eid: 'b2' }));

  body.push(cap(36, 420, '权重梯度在同一步顺手算出：dL/dW1 = xᵀ·dL/dh1，dL/dW2 = h1ᵀ·dL/dh2（跨 token 求和）', { mono: true, size: 10 }));
  body.push(cap(36, 440, '一个 tensor 被多处使用时，各条回传路径的梯度相加（式 (2)）—— .grad 的 += 累加由此而来', { size: 10 }));

  return scene(720, 456, body, { label: '双层 MLP 的前向数据流与反向梯度流：反向从种子 dL/dL=1 出发逐节点执行 vjp，参数边喂入前向' }).svg();
}

/* ============================================================
 * 1.1 §3（afterHeading）— 两种乘法顺序：物化 Jacobian vs vjp 链
 * ============================================================ */
function vjpOrder() {
  const UID = 't1f';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '同一条链式法则，两种乘法顺序：从右往左先建矩阵，从左往右只传向量', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：从右往左（矩阵×矩阵）
  body.push(gradCard(UID, 'bad', 36, 56, 320, 150, '#cf9d92'));
  body.push(cap(52, 78, '从右往左：矩阵 × 矩阵', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  [0, 1, 2].forEach((i) => {
    const x = 52 + i * 62;
    body.push(`<rect x="${x}" y="96" width="44" height="44" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/>`);
    for (let r = 1; r < 4; r++) body.push(`<line x1="${x}" y1="${96 + r * 11}" x2="${x + 44}" y2="${96 + r * 11}" stroke="var(--seal)" stroke-opacity="0.35" stroke-width="0.6"/>`);
    for (let c = 1; c < 4; c++) body.push(`<line x1="${x + c * 11}" y1="96" x2="${x + c * 11}" y2="140" stroke="var(--seal)" stroke-opacity="0.35" stroke-width="0.6"/>`);
    if (i < 2) body.push(cap(x + 53, 122, '×', { size: 11, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(252, 112, '每层先物化', { size: 9.5 }));
  body.push(cap(252, 128, 'n×n Jacobian', { mono: true, size: 9.5 }));
  body.push(cap(52, 162, '一层、一个 step、一份 Jacobian', { size: 9.5 }));
  body.push(cap(52, 184, '128 GiB / 层', { mono: true, size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(170, 184, '2.2×10¹² FLOPs / token', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  // 右：从左往右（向量×Jacobian = vjp）
  body.push(gradCard(UID, 'ok', 380, 56, 304, 150, '#a9bfa9'));
  body.push(cap(396, 78, '从左往右：行向量 × Jacobian = vjp', { size: 11, weight: '650' }));
  [0, 1, 2].forEach((i) => {
    const x = 396 + i * 74;
    body.push(`<rect x="${x}" y="96" width="10" height="44" rx="3" fill="#a9bfa9"/>`);
    if (i < 2) {
      body.push(`<line class="dia-edge" x1="${x + 12}" y1="118" x2="${x + 70}" y2="118"/>`);
      body.push(arrowHead(x + 70, 118, 1, 0));
    }
  });
  body.push(cap(620, 112, '每步只传', { size: 9.5 }));
  body.push(cap(620, 128, '一条向量', { size: 9.5 }));
  body.push(cap(396, 162, '闭式直接写出乘积结果，矩阵不建', { size: 9.5 }));
  body.push(cap(396, 184, '额外内存 O(n)', { mono: true, size: 11, weight: '650' }));
  body.push(cap(520, 184, 'Jacobian 从不物化', { size: 10 }));

  // 内存对比条（真实比例）
  body.push(cap(36, 236, '一层 Jacobian 的内存 vs 同尺度下一个线性层 save 的输入（d=4096、M=4096，bf16）', { size: 10 }));
  body.push(cap(200, 259, '物化 Jacobian 128 GiB', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="210" y="248" width="470" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(200, 283, 'save 的输入 32 MiB', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="210" y="272" width="2" height="16" rx="1" fill="#a9bfa9"/>`);
  body.push(cap(220, 283, '= 1/4096：右条按真实比例不足 1 像素，画 2 像素示意', { size: 9 }));

  body.push(callout(36, 300, 648, 'Jacobian 在推导里出现，在内存里从不出现 —— vjp 闭式把矩阵整个消掉'));
  body.push(cap(36, 346, '逐元素算子的 vjp 是 g⊙φ′(x)（O(n) 乘加）；matmul 的 vjp 是另一次同样形状的 matmul（1.2 §2）', { size: 9.5 }));
  body.push(cap(36, 364, 'fan-out 节点把多条回传路径的 adjoint 相加再继续左传（式 (2)）', { size: 9.5 }));

  return scene(720, 380, body, { label: '链式法则两种乘法顺序：从右往左物化 n×n Jacobian 每层 128 GiB，从左往右 vjp 只传向量额外内存 O(n)' }).svg();
}

/* ============================================================
 * 1.1 §4（afterHeading）— 前向模式 vs 反向模式的能力不对称
 * ============================================================ */
function modeAsymmetry() {
  const UID = 't1g';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 26, '前向模式一次只问一个输入方向；反向模式一次拿全部输入的梯度', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：jvp 切线向右
  body.push(gradCard(UID, 'cool', 36, 56, 320, 120, '#aebcd2'));
  body.push(cap(52, 78, '前向模式（jvp）：切线向右传', { size: 11, weight: '650' }));
  body.push(card(UID, 'warm', 52, 92, 104, 28, '#cbb98d', 'ẋ₀ 一个方向', null, { tsize: 10 }));
  body.push(`<line class="dia-edge" x1="158" y1="106" x2="196" y2="106"/>`);
  body.push(arrowHead(196, 106, 1, 0));
  body.push(card(UID, 'cool', 200, 92, 140, 28, '#aebcd2', 'L 沿该方向的导数', null, { tsize: 10, mono: false }));
  body.push(cap(52, 146, '一巡 = 一个输入方向的导数', { size: 9.5 }));
  body.push(cap(52, 162, '求全梯度要 n 巡（逐输入方向喂单位切线）', { size: 9.5 }));

  // 右：vjp adjoint 向左
  body.push(gradCard(UID, 'warm', 380, 56, 304, 120, '#cbb98d'));
  body.push(cap(396, 78, '反向模式（vjp）：adjoint 向左传', { size: 11, weight: '650' }));
  body.push(card(UID, 'seal', 608, 92, 60, 28, '#a83228', '种子 1', null, { tsize: 10, tcolor: 'var(--paper-raised)' }));
  body.push(`<line class="dia-edge" x1="606" y1="106" x2="568" y2="106"/>`);
  body.push(arrowHead(568, 106, -1, 0));
  body.push(card(UID, 'warm', 424, 92, 140, 28, '#cbb98d', '全部输入的梯度', null, { tsize: 10, mono: false }));
  body.push(cap(396, 146, '一巡 = 该输出对全部输入的梯度', { size: 9.5 }));
  body.push(cap(396, 162, '求全梯度只要 m 巡（逐输出分量喂种子）', { size: 9.5 }));

  body.push(cap(36, 204, 'LLM 的比值：n = 参数量 ≈ 7×10⁹，m = 损失分量数 = 1', { size: 10.5 }));
  body.push(gradCard(UID, 'seal', 36, 220, 320, 64, '#a83228'));
  body.push(cap(52, 244, '前向模式求全梯度', { size: 12, color: 'var(--paper-raised)' }));
  body.push(cap(52, 268, '≈ 7×10⁹ 巡 ≈ 14 年', { mono: true, size: 13, weight: '650', color: 'var(--paper-raised)' }));
  body.push(gradCard(UID, 'ok', 380, 220, 304, 64, '#a9bfa9'));
  body.push(cap(396, 244, '反向模式求全梯度', { size: 12 }));
  body.push(cap(396, 268, '1 巡 ≈ 0.1 秒', { mono: true, size: 13, weight: '650' }));

  body.push(cap(36, 306, 'batch 4096 token 一次前向约 6×10¹³ FLOPs；按 10¹⁵ FLOPS 有效吞吐折算（可持续吞吐，非峰值）', { size: 9.5 }));
  body.push(callout(36, 322, 648, '九个数量级的差距没有工程补救空间 —— LLM 只能反向模式；代价是中间值必须活到反向路过'));

  return scene(720, 362, body, { label: '前向模式一巡一个输入方向需 n 巡约 14 年，反向模式一巡拿全部输入梯度约 0.1 秒' }).svg();
}

/* ============================================================
 * 1.1 §6（afterHeading）— grad_fn 链 + 就绪引擎 + save + 四 API
 * ============================================================ */
function autogradEngine() {
  const UID = 't1h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 26, 'loss.backward() 背后：grad_fn 指针链 + 就绪即触发的引擎', { size: 12.5, color: 'var(--ink-soft)' }));

  const loss = node({ id: 'loss', x: 36, y: 64, w: 120, h: 44 });
  const mlb = node({ id: 'mlb', x: 200, y: 64, w: 180, h: 44 });
  nodes.push(loss, mlb);
  body.push(card(UID, 'seal', 36, 64, 120, 44, '#a83228', 'loss', '种子 adjoint = 1', { tsize: 12.5, tcolor: 'var(--paper-raised)', ssize: 9, scolor: 'var(--paper-raised)' }));
  body.push(card(UID, 'cool', 200, 64, 180, 44, '#aebcd2', 'MyLinearBackward', 'grad_fn 节点', { tsize: 12, ssize: 9 }));
  body.push(edge(loss, mlb, { nodes, pulse: true, dur: 1.2, uid: UID, eid: 'e0' }));
  body.push(cap(178, 58, 'next_functions', { mono: true, size: 8.5, anchor: 'middle' }));
  ['x', 'W', 'b'].forEach((p, i) => {
    const x = 430 + i * 88;
    const n = node({ id: `acc${i}`, x, y: 64, w: 80, h: 44 });
    nodes.push(n);
    body.push(card(UID, 'chip', x, 64, 80, 44, '#c6c0af', 'AccumulateGrad', `.grad += (${p})`, { tsize: 8.5, ssize: 8.5 }));
  });
  // 扇出总线：从 mlb 右缘上绕到三个 accumulator 顶缘，避免横线穿卡
  const bus = 'M 380 86 H 400 V 50 H 646';
  body.push(`<path class="dia-edge" d="${bus}"/>`);
  body.push(easePulse(bus, 0.4, 1.6));
  [470, 558, 646].forEach((cx) => {
    body.push(`<line class="dia-edge" x1="${cx}" y1="50" x2="${cx}" y2="62"/>`);
    body.push(arrowHead(cx, 62, 0, 1));
  });
  body.push(cap(520, 40, '三条边指回叶子的 accumulator', { size: 8.5, anchor: 'middle' }));

  body.push(gradCard(UID, 'warm', 36, 140, 320, 96, '#cbb98d'));
  body.push(cap(52, 162, 'ctx.save_for_backward', { size: 11.5, weight: '650' }));
  body.push(cap(52, 182, 'matmul 存两个输入（两个 vjp 各要一个）', { size: 9.5 }));
  body.push(cap(52, 198, 'softmax 只存输出 p；embedding 只存下标', { size: 9.5 }));
  body.push(cap(52, 214, '被 save 的 tensor 活到该次反向执行完', { size: 9.5 }));

  body.push(gradCard(UID, 'cool', 380, 140, 304, 96, '#aebcd2'));
  body.push(cap(396, 162, '引擎：依赖逆序调度', { size: 11.5, weight: '650' }));
  body.push(cap(396, 182, '全部下游 adjoint 到齐（fan-in 求和完）', { size: 9.5 }));
  body.push(cap(396, 198, '→ 进就绪队列，按设备分 worker 执行', { size: 9.5 }));
  body.push(cap(396, 214, '算完即触发上游；DDP hook 挂 accumulator', { size: 9.5 }));

  body.push(cap(36, 262, '版本计数是保险丝：save 过的 tensor 被原地修改 → 反向报「modified by an inplace operation」', { size: 9.5 }));
  const apis = [
    ['retain_graph=True', '保存量活下来，可多次反向', 36, 160],
    ['no_grad', '不记录，图不生长', 208, 150],
    ['inference_mode', '再关版本计数与 view 跟踪', 370, 160],
    ['detach()', '共享存储但截断梯度', 542, 142],
  ];
  apis.forEach(([t, s, x, w], i) => {
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.2).toFixed(1)}">${card(UID, 'chip', x, 280, w, 40, '#c6c0af', t, s, { tsize: 10.5, ssize: 9, mono: true })}</g>`);
  });
  body.push(callout(36, 336, 648, '坑：对 save 过的 tensor 做 in-place 修改，报错现场离肇事点很远 —— 要改值先 clone'));

  return scene(720, 376, body, { label: 'autograd 引擎：loss 经 grad_fn 链指回三个 AccumulateGrad，save_for_backward 决定激活内存，四个图模式 API 语义各异' }).svg();
}

/* ============================================================
 * 1.2 §2（block 0）— matmul 前向/反向三式与 FLOPs 计数
 * ============================================================ */
function matmulBackward() {
  const UID = 't1b0';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['chip', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 26, 'matmul 的反向 = 两次同样形状的 matmul：每个可微输入各一份 vjp', { size: 12.5, color: 'var(--ink-soft)' }));

  /* 前向：A/B 叠左，Y 右 */
  body.push(cap(36, 56, '前向', { size: 11, weight: '650' }));
  const A = node({ id: 'A', x: 36, y: 64, w: 120, h: 40 });
  const B = node({ id: 'B', x: 36, y: 116, w: 120, h: 40 });
  const Y = node({ id: 'Y', x: 250, y: 90, w: 150, h: 44 });
  nodes.push(A, B, Y);
  body.push(card(UID, 'warm', 36, 64, 120, 40, '#cbb98d', 'A [m, k]', null, { tsize: 12 }));
  body.push(card(UID, 'warm', 36, 116, 120, 40, '#cbb98d', 'B [k, n]', null, { tsize: 12 }));
  body.push(card(UID, 'cool', 250, 90, 150, 44, '#aebcd2', 'Y = A·B', '[m, n]', { tsize: 12.5, ssize: 9.5 }));
  body.push(edge(A, Y, { nodes, pulse: true, dur: 1.4, uid: UID, eid: 'fa' }));
  body.push(edge(B, Y, { nodes, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'fb' }));
  body.push(cap(203, 84, '2mnk', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  /* 反向：右→左，显式端口防穿卡 */
  body.push(cap(36, 172, '反向', { size: 11, weight: '650' }));
  const G = node({ id: 'G', x: 560, y: 180, w: 124, h: 44 });
  const Bt = node({ id: 'Bt', x: 380, y: 180, w: 110, h: 44 });
  const dA = node({ id: 'dA', x: 190, y: 180, w: 130, h: 44 });
  const At = node({ id: 'At', x: 380, y: 252, w: 110, h: 44 });
  const dB = node({ id: 'dB', x: 190, y: 252, w: 130, h: 44 });
  nodes.push(G, Bt, dA, At, dB);
  body.push(card(UID, 'seal', 560, 180, 124, 44, '#a83228', 'G = ∂L/∂Y', '[m, n]', { tsize: 12, tcolor: 'var(--paper-raised)', ssize: 9.5, scolor: 'var(--paper-raised)' }));
  body.push(card(UID, 'chip', 380, 180, 110, 44, '#c6c0af', 'Bᵀ [n, k]', '前向存下的 B', { tsize: 11, ssize: 9 }));
  body.push(card(UID, 'cool', 190, 180, 130, 44, '#aebcd2', 'dA = G·Bᵀ', '[m, k]', { tsize: 12, ssize: 9.5 }));
  body.push(card(UID, 'chip', 380, 252, 110, 44, '#c6c0af', 'Aᵀ [k, m]', '前向存下的 A', { tsize: 11, ssize: 9 }));
  body.push(card(UID, 'cool', 190, 252, 130, 44, '#aebcd2', 'dB = Aᵀ·G', '[k, n]', { tsize: 12, ssize: 9.5 }));
  // G → Bt → dA（右向左直线 + 箭头 + 脉冲）
  body.push(`<line class="dia-edge" x1="558" y1="202" x2="492" y2="202"/>`);
  body.push(arrowHead(492, 202, -1, 0));
  body.push(easePulse('M 558 202 H 492', 0.9, 1.2));
  body.push(`<line class="dia-edge" x1="378" y1="202" x2="322" y2="202"/>`);
  body.push(arrowHead(322, 202, -1, 0));
  body.push(easePulse('M 378 202 H 322', 1.15, 1.2));
  // G → At → dB
  const gAt = 'M 622 224 V 274 H 492';
  body.push(`<path class="dia-edge" d="${gAt}"/>`);
  body.push(arrowHead(492, 274, -1, 0));
  body.push(easePulse(gAt, 1.05, 1.4));
  body.push(`<line class="dia-edge" x1="378" y1="274" x2="322" y2="274"/>`);
  body.push(arrowHead(322, 274, -1, 0));
  body.push(easePulse('M 378 274 H 322', 1.3, 1.2));
  body.push(cap(350, 172, '2mnk', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(350, 244, '2mnk', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 320, '形状核对：G·Bᵀ = [m,n]×[n,k] = [m,k] ✓ · Aᵀ·G = [k,m]×[m,n] = [k,n] ✓（梯度必与参数形状相同）', { mono: true, size: 9.5 }));
  body.push(cap(36, 340, '合计 4mnk = 2 × 前向 —— 「反向 ≈ 2× 前向」的精确出处，6ND 的 4N 由此而来', { size: 11, color: 'var(--seal-deep)', weight: '650' }));

  return scene(720, 356, body, { label: 'matmul 反向：dA = G·Bᵀ 与 dB = Aᵀ·G 各一次同样形状的 matmul，合计恰为前向两倍' }).svg();
}

/* ============================================================
 * 1.2 §10（block 1）— fused / chunked CE：logits 永不全量物化
 * ============================================================ */
function fusedChunkedCE() {
  const UID = 't1b1';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['op', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, 'fused / chunked CE：隐状态按行分块过输出头，[M, V] logits 永不全量物化', { size: 12.5, color: 'var(--ink-soft)' }));

  const H = node({ id: 'H', x: 36, y: 70, w: 130, h: 52 });
  nodes.push(H);
  body.push(card(UID, 'warm', 36, 70, 130, 52, '#cbb98d', 'H [M, d]', '隐状态（本就要存）', { tsize: 12.5, ssize: 9.5, mono: true }));
  body.push(cap(101, 142, '按行分块 · 块长 M_c', { size: 9.5, anchor: 'middle' }));

  const chunks = [];
  for (let i = 0; i < 3; i++) {
    const c = node({ id: `c${i}`, x: 190 + i * 12, y: 50 + i * 34, w: 96, h: 30 });
    nodes.push(c); chunks.push(c);
    body.push(`<g class="sig-cell" style="--i:${(i * 0.5).toFixed(1)}">${card(UID, 'warm', 190 + i * 12, 50 + i * 34, 96, 30, '#cbb98d', `H_c${['¹', '²', '³'][i]}`, null, { tsize: 11 })}</g>`);
  }
  body.push(cap(238, 172, '… 逐块滑入', { size: 9.5, anchor: 'middle' }));

  body.push(zone({ x: 320, y: 44, w: 190, h: 140, label: '片上 buffer（不落 HBM）', tone: 'seal' }));
  const Z = node({ id: 'Z', x: 336, y: 88, w: 158, h: 52 });
  nodes.push(Z);
  body.push(card(UID, 'cool', 336, 88, 158, 52, '#aebcd2', 'Z_c = H_c·Wᵀ', '[M_c, V] 临时物化', { tsize: 12, ssize: 9 }));
  const LS = node({ id: 'ls', x: 540, y: 56, w: 144, h: 44 });
  const PL = node({ id: 'pl', x: 540, y: 124, w: 144, h: 44 });
  nodes.push(LS, PL);
  body.push(card(UID, 'op', 540, 56, 144, 44, '#9fb0c6', '行内 logsumexp', 'V 维流式 max / sum', { tsize: 11.5, ssize: 8.5, mono: false }));
  body.push(card(UID, 'seal', 540, 124, 144, 44, '#a83228', 'partial loss', '标量 · 跨块累加', { tsize: 12, ssize: 9, tcolor: 'var(--paper-raised)', scolor: 'var(--paper-raised)' }));

  body.push(edge(H, chunks[1], { nodes, pulse: true, dur: 1.5, uid: UID, eid: 'h0' }));
  chunks.forEach((c, i) => {
    body.push(edge(c, [336, 114], { nodes, portFrom: c.right, pulse: true, dur: 1.5, delay: 0.3 + i * 0.5, uid: UID, eid: `c${i}`, arrow: i === 2 }));
  });
  body.push(edge(Z, LS, { nodes, portFrom: Z.right, portTo: LS.left, pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 'z1' }));
  body.push(edge(LS, PL, { nodes, portFrom: LS.bottom, portTo: PL.top, pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'z2' }));

  const PE = node({ id: 'pe', x: 336, y: 224, w: 158, h: 44 });
  nodes.push(PE);
  body.push(card(UID, 'seal', 336, 224, 158, 44, '#a83228', 'p − e_y（式 5）', '就地覆写 Z_c', { tsize: 12, ssize: 9, tcolor: 'var(--paper-raised)', scolor: 'var(--paper-raised)' }));
  body.push(`<circle class="sig-diag" style="--i:1" cx="415" cy="196" r="8" fill="none" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(edge(Z, PE, { nodes, portFrom: Z.bottom, portTo: PE.top, pulse: true, dur: 1.3, delay: 2.0, uid: UID, eid: 'b0', dash: true }));
  body.push(cap(396, 214, '反向：块内重算或前向顺手完成', { size: 9.5, anchor: 'end' }));

  const dH = node({ id: 'dH', x: 60, y: 300, w: 210, h: 48 });
  const dW = node({ id: 'dW', x: 430, y: 300, w: 254, h: 48 });
  nodes.push(dH, dW);
  body.push(card(UID, 'cool', 60, 300, 210, 48, '#aebcd2', 'dH_c = (p − e_y)·W', '[M_c, d]', { tsize: 12, ssize: 9.5 }));
  body.push(card(UID, 'cool', 430, 300, 254, 48, '#aebcd2', 'dW += H_cᵀ·(p − e_y)', '[d, V] · 跨块累加（§2 推论 1）', { tsize: 12, ssize: 9 }));
  body.push(edge(PE, dH, { nodes, portFrom: PE.left, portTo: dH.top, pulse: true, dur: 1.5, delay: 2.4, uid: UID, eid: 'b1' }));
  body.push(edge(PE, dW, { nodes, portFrom: PE.right, portTo: dW.top, pulse: true, dur: 1.5, delay: 2.55, uid: UID, eid: 'b2' }));

  body.push(cap(36, 376, '峰值显存 O(M_c·V)：M_c = 2048、V = 128256 → 块 logits ≈ 0.49 GiB（完整 [M,V] bf16 logits 7.8 GiB 的 1/16）', { mono: true, size: 10 }));
  body.push(cap(36, 396, 'logits 是损失的直接输入，checkpointing 省不掉它 —— fused CE 必须单独计算；Liger 报告：吞吐 +20%、显存 −60%', { size: 10 }));

  return scene(720, 412, body, { label: 'fused/chunked CE：隐状态按行分块在片上投影出 logits 块，logsumexp 流式聚合，反向以 p−e_y 就地覆写' }).svg();
}

/* ============================================================
 * 1.2 §4（afterHeading）— 分步爆炸 vs 融合有界
 * ============================================================ */
function fusedCeBound() {
  const UID = 't1i';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 26, '同一个梯度，两条路径：分步走会构造 1/p_y 而爆炸，融合走 p − e_y 恒有界', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 56, 320, 140, '#cf9d92'));
  body.push(cap(52, 78, '分步：先 −1/p_y 再乘 softmax Jacobian', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge" x1="52" y1="150" x2="340" y2="150"/>`);
  body.push(`<path d="M 60 148 C 120 146, 150 140, 162 96" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(arrowHead(162, 96, 0.2, -1));
  body.push(cap(180, 112, 'p_y → 0 时 |−1/p_y| 爆炸', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 176, 'bf16 上限 ≈ 3.4×10³⁸', { mono: true, size: 9.5 }));
  body.push(cap(200, 176, 'p_y < 3×10⁻³⁹ 即溢出', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'ok', 380, 56, 304, 140, '#a9bfa9'));
  body.push(cap(396, 78, '融合：p − e_y 一步到位', { size: 10.5, weight: '650' }));
  body.push(`<rect x="396" y="112" width="272" height="28" rx="6" fill="#dfe9df" stroke="#a9bfa9"/>`);
  body.push(`<line x1="396" y1="126" x2="668" y2="126" stroke="#a9bfa9" stroke-width="0.8"/>`);
  body.push(cap(532, 104, '每个分量恒在 [−1, 1]', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(396, 156, '−1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(532, 156, '0', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(668, 156, '1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(396, 180, '学会的 token 梯度 → 0；错的目标分量 ≈ −1', { size: 9.5 }));

  body.push(cap(36, 224, '代数上两路恒等：代入 g = −δ/p_y 后 p⊙(g − ⟨p,g⟩) 化简即 p − e_y；差别只在数值', { size: 9.5 }));
  body.push(callout(36, 240, 648, '融合路径从不构造目标概率的倒数 —— 奇点根本不存在；CE 经这个算子永不爆炸'));
  body.push(cap(36, 286, '归约因子另算：mean 归约带 1/M，sum 不带；漏乘或乘两次 = M 倍梯度尺度错误（1.5 与 §10 同源）', { size: 9.5 }));

  return scene(720, 306, body, { label: 'softmax-CE 两条反向路径：分步构造 −1/p_y 在 p_y 趋零时溢出，融合 p−e_y 每个分量恒在 −1 到 1' }).svg();
}

/* ============================================================
 * 1.2 §9（afterHeading）— FlashAttention 反向存什么
 * ============================================================ */
function faBackwardStore() {
  const UID = 't1j';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'FlashAttention 反向：不存 N×N 的概率矩阵，存 O 与行统计、按块重算', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 56, 320, 120, '#cf9d92'));
  body.push(cap(52, 78, '标准实现：存 S 与 P 两张', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(`<rect x="52" y="92" width="64" height="64" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/>`);
  for (let r = 1; r < 8; r++) body.push(`<line x1="52" y1="${92 + r * 8}" x2="116" y2="${92 + r * 8}" stroke="var(--seal)" stroke-opacity="0.3" stroke-width="0.5"/>`);
  for (let c = 1; c < 8; c++) body.push(`<line x1="${52 + c * 8}" y1="92" x2="${52 + c * 8}" y2="156" stroke="var(--seal)" stroke-opacity="0.3" stroke-width="0.5"/>`);
  body.push(cap(130, 104, 'P [N,N]', { mono: true, size: 9.5 }));
  body.push(cap(130, 124, '单头单层 32 MiB', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(130, 144, '32 头 32 层两张 = 64 GiB', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'ok', 380, 56, 304, 120, '#a9bfa9'));
  body.push(cap(396, 78, 'FlashAttention：存 Q,K,V,O + 行统计', { size: 10.5, weight: '650' }));
  ['Q', 'K', 'V', 'O'].forEach((t, i) => {
    const x = 396 + i * 26;
    body.push(`<rect x="${x}" y="92" width="18" height="48" rx="3" fill="#a9bfa9"/>`);
    body.push(cap(x + 9, 152, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(card(UID, 'warm', 508, 92, 64, 22, '#cbb98d', 'ℓ, m', null, { tsize: 9.5 }));
  body.push(cap(508, 132, '行统计 32 KiB', { mono: true, size: 10 }));
  body.push(cap(508, 152, '只多 O(N)', { mono: true, size: 10 }));
  body.push(cap(600, 104, '三个数量级', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(600, 120, '的差', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 204, '反向按块两重循环：从 Q,K 重算 S,P，块内用完即弃；D_i = ⟨O_i, dO_i⟩ 不经 P 算出', { size: 9.5 }));
  const chips = [
    ['前向 2 次 matmul', 'cool', 36, 150],
    ['重算 QKᵀ 1 次', 'warm', 200, 130],
    ['五条闭式 4 次', 'cool', 344, 130],
    ['反向/前向 = 2.5', 'seal', 488, 196],
  ];
  chips.forEach(([t, g, x, w], i) => {
    body.push(card(UID, g, x, 224, w, 36, g === 'seal' ? '#a83228' : g === 'warm' ? '#cbb98d' : '#aebcd2', t, null, { tsize: 11, tcolor: g === 'seal' ? 'var(--paper-raised)' : undefined }));
    if (i < 3) {
      body.push(`<line class="dia-edge" x1="${x + w + 2}" y1="242" x2="${chips[i + 1][2] - 2}" y2="242"/>`);
      body.push(arrowHead(chips[i + 1][2] - 2, 242, 1, 0));
    }
  });
  body.push(cap(36, 286, '多出的 0.5 就是重算的标价；IO 从 Θ(Nd+N²) 降到 Θ(N²d²/M_sram)，FLOPs 没省、省的是内存与访存', { size: 9.5 }));
  body.push(callout(36, 302, 648, '重算不是近似：重算的 S 与前向同一批数，梯度与存 P 的方案逐位一致', { tone: 'ink' }));
  body.push(cap(36, 348, 'attention 内 dropout 不存 O(N²) mask：存前向 RNG 状态、反向重抽（Philox 计数器型）', { size: 9.5 }));

  return scene(720, 364, body, { label: 'FlashAttention 反向存储对照：标准存 P 单头单层 32 MiB，FA 存 QKV O 加行统计 32 KiB，反向 5 次 matmul 比前向 2.5 倍' }).svg();
}

/* ============================================================
 * 1.3 §3（block 0）— fp16 混合精度环路
 * ============================================================ */
function mixedPrecisionLoop() {
  const UID = 't1c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['op', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, 'fp16 混合精度一个 step：先放大 S 倍再除回，实数恒等；工程全在「哪一步用什么精度」', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 30, y: 48, w: 180, h: 300, label: 'fp32 高精度侧' }));
  const TH = node({ id: 'th', x: 52, y: 76, w: 136, h: 52 });
  const UN = node({ id: 'un', x: 52, y: 176, w: 136, h: 48 });
  const G3 = node({ id: 'g3', x: 52, y: 248, w: 136, h: 36 });
  const ST = node({ id: 'st', x: 52, y: 300, w: 136, h: 40 });
  nodes.push(TH, UN, G3, ST);
  body.push(card(UID, 'warm', 52, 76, 136, 52, '#cbb98d', 'θ fp32 主权重', 'optimizer 持有', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'op', 52, 176, 136, 48, '#9fb0c6', 'unscale', '÷S + inf/NaN 检查', { tsize: 12, ssize: 8.5 }));
  body.push(card(UID, 'warm', 52, 248, 136, 36, '#cbb98d', 'g fp32', null, { tsize: 12 }));
  body.push(card(UID, 'op', 52, 300, 136, 40, '#9fb0c6', 'optimizer.step', '更新 θ', { tsize: 10.5, ssize: 9 }));
  body.push(`<circle class="sig-diag" style="--i:1.2" cx="200" cy="166" r="7" fill="none" stroke="var(--seal)" stroke-width="1.2"/>`);

  body.push(zone({ x: 240, y: 48, w: 450, h: 210, label: 'fp16 前向反向（乘 fp16 · 累加 fp32）', tone: 'seal' }));
  const W = node({ id: 'w', x: 262, y: 76, w: 130, h: 48 });
  const FW = node({ id: 'fw', x: 432, y: 76, w: 150, h: 48 });
  const LL = node({ id: 'll', x: 616, y: 76, w: 62, h: 48 });
  const SC = node({ id: 'sc', x: 610, y: 160, w: 74, h: 40 });
  const BK = node({ id: 'bk', x: 392, y: 160, w: 150, h: 48 });
  const SG = node({ id: 'sg', x: 252, y: 160, w: 118, h: 48 });
  nodes.push(W, FW, LL, SC, BK, SG);
  body.push(card(UID, 'warm', 262, 76, 130, 48, '#cbb98d', 'w fp16 副本', 'round_16(θ)', { tsize: 12, ssize: 9 }));
  body.push(card(UID, 'op', 432, 76, 150, 48, '#9fb0c6', '前向', 'GEMM fp16 乘 · fp32 累加', { tsize: 12.5, ssize: 8.5, mono: false }));
  body.push(card(UID, 'seal', 616, 76, 62, 48, '#a83228', 'L', null, { tsize: 14, tcolor: 'var(--paper-raised)' }));
  body.push(card(UID, 'op', 610, 160, 74, 40, '#9fb0c6', '×S', '放大', { tsize: 12.5, ssize: 9 }));
  body.push(card(UID, 'op', 392, 160, 150, 48, '#9fb0c6', '反向', 'vjp 链：线性 ⇒ S 穿透', { tsize: 12.5, ssize: 8.5, mono: false }));
  body.push(card(UID, 'warm', 252, 160, 118, 48, '#cbb98d', 'S·g', 'fp16 梯度', { tsize: 12.5, ssize: 9 }));

  body.push(edge(TH, W, { nodes, portFrom: TH.right, portTo: W.left, pulse: true, dur: 1.4, uid: UID, eid: 'a0' }));
  body.push(cap(225, 92, 'round_16', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge(W, FW, { nodes, pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 'a1' }));
  body.push(edge(FW, LL, { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'a2' }));
  body.push(edge(LL, SC, { nodes, portFrom: LL.bottom, portTo: SC.top, pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 'a3' }));
  // 右→左的三段用直线 + 箭头，避免贝塞尔控制点穿卡
  body.push(`<line class="dia-edge" x1="608" y1="180" x2="544" y2="184"/>`);
  body.push(arrowHead(544, 184, -1, 0.06));
  body.push(easePulse('M 608 180 L 544 184', 1.1, 1.3));
  body.push(`<line class="dia-edge" x1="390" y1="184" x2="372" y2="184"/>`);
  body.push(arrowHead(372, 184, -1, 0));
  body.push(easePulse('M 390 184 H 372', 1.35, 1.2));
  body.push(`<line class="dia-edge" x1="250" y1="184" x2="190" y2="200"/>`);
  body.push(arrowHead(190, 200, -1, 0.27));
  body.push(easePulse('M 250 184 L 190 200', 1.6, 1.3));
  body.push(edge(UN, G3, { nodes, portFrom: UN.bottom, portTo: G3.top, pulse: true, dur: 1.1, delay: 1.85, uid: UID, eid: 'a7' }));
  body.push(edge(G3, ST, { nodes, portFrom: G3.bottom, portTo: ST.top, pulse: true, dur: 1.1, delay: 2.05, uid: UID, eid: 'a8' }));
  const ret = 'M 52 320 H 18 V 100 H 52';
  body.push(`<path class="dia-edge strong" d="${ret}"/>`);
  body.push(easePulse(ret, 2.3, 2.2));
  body.push(cap(26, 296, 'θ ← θ − η·u(g)', { mono: true, size: 8.5 }));

  // 激活产自前向卡：虚线源挂 FW（权重副本 w 只是前向的输入，不是激活的来源）
  body.push(edge(FW, BK, { nodes, portFrom: FW.bottom, portTo: BK.top, uid: UID, eid: 'x', dash: true, arrow: true }));
  body.push(cap(518, 142, 'fp16 激活存给反向', { size: 8.5 }));

  body.push(cap(240, 286, 'S 的可行窗口（式 4）：2⁻²⁴/g_min ≤ S < 65504/g_max —— 下不压死、上不溢出', { mono: true, size: 9.5 }));
  body.push(cap(240, 304, 'bf16 与 fp32 同动态范围 ⇒ 这套 scaling 整个消失（§4），但 master weights 更不能省', { size: 9.5 }));
  body.push(cap(240, 322, 'S₀ = 2¹⁶ · 2000 步无溢出则 ×2 · 发现 inf/NaN 则跳步并 ÷2（GradScaler 默认）', { mono: true, size: 9 }));

  return scene(720, 352, body, { label: 'fp16 混合精度环路：fp32 主权重舍入出 fp16 副本跑前向反向，梯度经 unscale 与溢出检查后回 fp32 更新' }).svg();
}

/* ============================================================
 * 1.3 §1（afterHeading）— 五种浮点格式位布局（条宽按真实位数）
 * ============================================================ */
function floatFormats() {
  const UID = 't1k';
  const body = [];
  body.push(gradDefs(UID, [['exp', '#f7edde', '#f0e1c8'], ['man', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 26, '五种浮点格式：指数位买范围、尾数位买精度（同一份位预算的两种花法）', { size: 12.5, color: 'var(--ink-soft)' }));

  const rows = [
    ['fp32', 8, 23, '最大 3.40×10³⁸ · 最小正规 2⁻¹²⁶ · 间隔 2⁻²³'],
    ['fp16', 5, 10, '最大 65504 · 最小正规 2⁻¹⁴ · 间隔 2⁻¹⁰'],
    ['bf16', 8, 7, '最大 3.39×10³⁸ · 最小正规 2⁻¹²⁶ · 间隔 2⁻⁷'],
    ['E4M3', 4, 3, '最大 448 · 最小正规 2⁻⁶ · 间隔 2⁻³ · 无 inf'],
    ['E5M2', 5, 2, '最大 57344 · 最小正规 2⁻¹⁴ · 间隔 2⁻²'],
  ];
  rows.forEach(([name, E, M, metrics], i) => {
    const y = 64 + i * 52;
    body.push(cap(36, y + 13, name, { mono: true, size: 11, weight: '650' }));
    body.push(`<rect x="110" y="${y}" width="6" height="16" rx="2" fill="var(--ink)" opacity="0.75"/>`);
    body.push(`<rect x="117" y="${y}" width="${E * 6}" height="16" rx="2" fill="url(#${UID}-exp)" stroke="#cbb98d" stroke-width="0.7"/>`);
    body.push(`<rect x="${118 + E * 6}" y="${y}" width="${M * 6}" height="16" rx="2" fill="url(#${UID}-man)" stroke="#aebcd2" stroke-width="0.7"/>`);
    body.push(cap(340, y + 13, metrics, { mono: true, size: 9 }));
  });

  body.push(cap(36, 340, '深灰 = 符号 1 位 · 暖 = 指数位 · 冷 = 尾数位；条宽按真实位数比例（每格 1 bit）', { size: 9.5 }));
  body.push(callout(36, 352, 648, 'E4M3 不表 inf、只留一个 NaN，把码位换成正规数：最大 240 → 448，范围 17 → 18 个 binade'));

  return scene(720, 392, body, { label: '五种浮点格式位布局条：符号 1 位加指数位加尾数位，条宽按真实位数比例，右侧最大正规数与间隔对照' }).svg();
}

/* ============================================================
 * 1.3 §3（afterHeading）— loss scaling 可行窗口 + GradScaler 进退
 * ============================================================ */
function scaleWindow() {
  const UID = 't1l';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'loss scaling：选 S 使 S·g 下不压死（2⁻²⁴）、上不溢出（65504）', { size: 12.5, color: 'var(--ink-soft)' }));

  const X = (e) => 60 + (e + 30) * 12;
  body.push(cap(70, 50, '实际梯度直方图（小值主导，左尾跌破 2⁻²⁴ 被压成零）', { size: 9.5 }));
  body.push(`<path d="M 60 108 C 100 100, 140 70, 180 60 C 220 52, 260 90, 300 106 L 300 108 Z" fill="var(--seal-wash)" opacity="0.85"/>`);
  // 绿带 = 梯度幅度轴上的 fp16 可表范围 [2⁻²⁴, 65504]（65504 ≈ 2¹⁶，右端取 X(16)）。
  // S 的可行窗口（式 4）是对乘数的约束、不在这条轴上——只留在底部公式行，两个量不混轴。
  body.push(`<rect x="${X(-24)}" y="74" width="${X(16) - X(-24)}" height="14" rx="4" fill="#dfe9df" stroke="#a9bfa9" fill-opacity="0.7"/>`);
  body.push(cap(372, 68, 'fp16 可表范围：S·g 应落进的区间', { size: 9.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="110" x2="660" y2="110"/>`);
  [[-24, '2⁻²⁴'], [-14, '2⁻¹⁴'], [0, '2⁰'], [15, '2¹⁵']].forEach(([e, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(e)}" y1="105" x2="${X(e)}" y2="115"/>`);
    body.push(cap(X(e), 128, lab, { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(`<line x1="${X(-24)}" y1="110" x2="${X(-24)}" y2="90" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(arrowHead(X(-24), 90, 0, -1));
  body.push(`<line x1="${X(16)}" y1="110" x2="${X(16)}" y2="90" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(arrowHead(X(16), 90, 0, -1));
  body.push(cap(X(-24), 146, '2⁻²⁴ 次正规下界', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(X(16), 146, '65504 溢出线（≈2¹⁶）', { mono: true, size: 9, anchor: 'middle' }));

  const gs = [
    ['S₀ = 2¹⁶ 起步', 'cool', 36, 150],
    ['2000 步无溢出 → ×2', 'ok', 200, 180],
    ['发现 inf/NaN → 跳步并 ÷2', 'bad', 394, 290],
  ];
  gs.forEach(([t, g, x, w], i) => {
    body.push(card(UID, g, x, 180, w, 44, g === 'bad' ? '#cf9d92' : g === 'ok' ? '#a9bfa9' : '#aebcd2', t, null, { tsize: 11, mono: false, tcolor: g === 'bad' ? 'var(--seal-deep)' : undefined }));
    if (i < 2) {
      body.push(`<line class="dia-edge" x1="${x + w + 2}" y1="202" x2="${gs[i + 1][2] - 2}" y2="202"/>`);
      body.push(arrowHead(gs[i + 1][2] - 2, 202, 1, 0));
      body.push(easePulse(`M ${x + w + 2} 202 H ${gs[i + 1][2] - 2}`, 0.4 + i * 0.4, 1.2));
    }
  });

  body.push(cap(36, 246, 'S 的可行窗口（式 4）：2⁻²⁴/g_min ≤ S < 65504/g_max —— 乘 S 把直方图右移 log₂S 格，落进 fp16 可表范围', { mono: true, size: 9.5 }));
  body.push(cap(36, 264, '语义：把 S 维持在「偶尔溢出」的边缘 —— 越大下溢越少，但离溢出上限越近', { size: 9.5 }));
  body.push(cap(36, 282, 'unscale 在 optimizer step 之前完成 ⇒ 裁剪阈值、weight decay 等超参一律不用改', { size: 9.5 }));
  body.push(callout(36, 296, 648, '坑：裁剪若在 unscale 之前做，阈值作用在放大后的梯度上，等效裁剪点随 scale 漂移'));

  return scene(720, 338, body, { label: 'fp16 可表范围数轴（2⁻²⁴ 到 65504）与实际梯度直方图：S 的可行窗口 2⁻²⁴/g_min ≤ S < 65504/g_max 把直方图移进可表范围；GradScaler 起步 2¹⁶、溢出减半跳步、2000 步翻倍' }).svg();
}

/* ============================================================
 * 1.4 §2（block 0）— 分段 checkpoint 时序 + 峰值两项（真实比例）
 * ============================================================ */
function checkpointTimeline() {
  const UID = 't1d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['op', '#e9edf2', '#d9e1ea']]));
  const K = 4;
  const BOUND = [96, 210, 324, 438, 552];
  const BY = 76;

  body.push(cap(36, 26, 'L 层切 k 段：前向只存段边界，反向逐段「取边界 → 重算 → vjp → 即弃」', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 98, '前向', { size: 11, weight: '650' }));
  const bounds = BOUND.map((cx, i) => {
    const n = node({ id: `x${i}`, x: cx - 22, y: BY, w: 44, h: 36 });
    nodes.push(n);
    body.push(`<g class="sig-cell" style="--i:${(i * 0.35).toFixed(2)}">${card(UID, 'warm', cx - 22, BY, 44, 36, '#cbb98d', `x${['₀', '₁', '₂', '₃', '₄'][i]}`, null, { tsize: 12.5 })}</g>`);
    return n;
  });
  const loss = node({ id: 'loss', x: 630, y: BY, w: 56, h: 36 });
  nodes.push(loss);
  body.push(card(UID, 'seal', 630, BY, 56, 36, '#a83228', 'L', null, { tsize: 13, tcolor: 'var(--paper-raised)' }));
  for (let i = 0; i < K; i++) {
    body.push(edge(bounds[i], bounds[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.35, uid: UID, eid: `f${i}` }));
    body.push(cap((BOUND[i] + BOUND[i + 1]) / 2, BY - 8, `段${i + 1}`, { size: 9.5, anchor: 'middle' }));
  }
  body.push(edge(bounds[K], loss, { nodes, pulse: true, dur: 1.1, delay: K * 0.35, uid: UID, eid: 'fl' }));
  // k=4 份 checkpoint 是 x₀..x₃；x₄（loss 输入）由反向重算段 k 得出，横线只盖到 x₃
  body.push(`<line class="dia-edge strong" x1="${BOUND[0]}" y1="${BY + 46}" x2="${BOUND[K - 1]}" y2="${BY + 46}"/>`);
  body.push(cap((BOUND[0] + BOUND[K - 1]) / 2, BY + 62, 'k 份边界 checkpoint 全程驻留（x₀ 到 x₃；x₄ 由重算得出）', { size: 10, anchor: 'middle' }));

  const KY = 176;
  body.push(cap(36, 200, '反向', { size: 11, weight: '650' }));
  const rc = node({ id: 'rc', x: 438, y: KY, w: 136, h: 44 });
  const vj = node({ id: 'vj', x: 288, y: KY, w: 110, h: 44 });
  nodes.push(rc, vj);
  body.push(card(UID, 'seal', 438, KY, 136, 44, '#a83228', '重算段 k', '激活即用即弃', { tsize: 12, ssize: 9, tcolor: 'var(--paper-raised)', scolor: 'var(--paper-raised)' }));
  body.push(card(UID, 'op', 288, KY, 110, 44, '#9fb0c6', 'vjp', '段内逐算子', { tsize: 12.5, ssize: 9 }));
  body.push(edge([BOUND[3], BY + 36], rc, { nodes, portTo: rc.top, uid: UID, eid: 'take', dash: true }));
  body.push(cap(475, 135, '取段 k 的入口激活（+ 恢复 RNG 态）', { size: 9.5 }));
  body.push(edge(loss, rc, { nodes, portFrom: loss.bottom, portTo: rc.right, pulse: true, dur: 1.4, delay: 2.2, uid: UID, eid: 'b0' }));
  body.push(edge(rc, vj, { nodes, portFrom: rc.left, portTo: vj.right, pulse: true, dur: 1.3, delay: 2.5, uid: UID, eid: 'b1' }));
  body.push(cap(210, 240, '… 段 k−1 … 段 2 … 段 1 同法', { size: 10, anchor: 'middle' }));
  body.push(edge(vj, [120, KY + 22], { nodes, portFrom: vj.left, pulse: true, dur: 1.6, delay: 2.9, uid: UID, eid: 'b2', dash: true }));

  // 峰值两项：示意 L=32、k=4 → 4a 与 8a，条宽 1:2 真实比例
  body.push(cap(96, 270, '峰值内存的两项（示意 L=32、k=4）', { size: 10 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="96" y="280" width="136" height="18" rx="4" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="235" y="280" width="272" height="18" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(164, 312, 'k 份 checkpoint = 4a', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(371, 312, '1 段重算 = (L/k)·a = 8a', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(96, 336, 'M(k) = k·a + (L/k)·a（式 2）；k* = √L 时 M = 2a√L（式 3）—— 激活从 O(L) 压到 O(√L)', { mono: true, size: 10 }));
  body.push(cap(96, 354, '代价：一次额外前向 ⇒ step 3 份 → 4 份（+33%）；selective 只重算 attention 核心可压到个位数 %（§3）', { size: 10 }));

  return scene(720, 370, body, { label: 'gradient checkpointing：前向只存段边界，反向逐段重算激活后 vjp；峰值两项 k·a 与 (L/k)·a 按 1:2 真实比例' }).svg();
}

/* ============================================================
 * 1.4 §1（afterHeading）— 一层激活字节清单：定长 vs T²
 * ============================================================ */
function activationBytes() {
  const UID = 't1m';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']], true));

  body.push(cap(36, 26, '一层激活的字节清单：定长项随 B·T 线性，attention 核心随 T² 二次', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 60, 'GPT-3 175B 几何（a=96、s=2048、h=12288）：5as/h = 80', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="70" width="170" height="26" rx="5" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="209" y="70" width="400" height="26" rx="5" fill="url(#${UID}-seal)"/>`);
  body.push(cap(121, 87, '定长 34·sbh', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(409, 87, 'attention 核心 5as²b = 80·sbh（70%）', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--paper-raised)' }));

  body.push(gradCard(UID, 'cool', 36, 120, 320, 110, '#aebcd2'));
  body.push(cap(52, 142, 'matmul 行：存输入', { size: 11, weight: '650' }));
  body.push(cap(52, 162, '权重梯度 XᵀG 要 X；输入梯度 GWᵀ 要 W', { size: 9.5 }));
  body.push(cap(52, 180, 'W 是参数、常驻显存，不算激活', { size: 9.5 }));
  body.push(cap(52, 198, '所以每个 matmul 行存的都是「输入」', { size: 9.5 }));

  body.push(gradCard(UID, 'warm', 380, 120, 304, 110, '#cbb98d'));
  body.push(cap(396, 142, '逐元素行：看导数能否用输出写', { size: 10.5, weight: '650' }));
  body.push(cap(396, 162, 'softmax 反向只用输出 P → 存输出', { size: 9.5 }));
  body.push(cap(396, 180, 'GeLU′ 无输出闭式 → 存输入 8sbh', { size: 9.5 }));
  body.push(cap(396, 198, 'dropout 掩码 1 字节，或由 RNG 态重建', { size: 9.5 }));

  body.push(cap(36, 258, '现代几何（h=4096、a=32、s=4096、b=1）：每 token 每层 ≈ 776 KB；32 层 ≈ 24 MB/token', { size: 9.5 }));
  body.push(cap(36, 276, 'B·T = 32768 的一个 step 全存约 800 GB —— 80 GB 单卡无望，重计算或并行切分至少启用其一', { size: 9.5 }));
  body.push(callout(36, 292, 648, 'T² 项占 GPT-3 层激活 70% —— 这是 selective recompute 只重算 attention 核心的全部动机'));
  body.push(cap(36, 338, 'FlashAttention 不物化 P，把 T² 项大头直接消掉；现代栈里 FA 管 T² 项、checkpoint 管定长项', { size: 9.5 }));

  return scene(720, 354, body, { label: '一层激活字节构成条：定长 34 sbh 与 attention 核心 80 sbh 按 34:80 真实比例；matmul 存输入、逐元素看导数闭式' }).svg();
}

/* ============================================================
 * 1.4 §3（afterHeading）— selective 的交易：重算零头算力换字节大头
 * ============================================================ */
function selectiveTrade() {
  const UID = 't1n';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 26, 'selective 的交易：重算字节大头但算力零头的 attention 核心，留下算力大头', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 56, 320, 120, '#cf9d92'));
  body.push(cap(52, 78, '重算：attention 核心（QKᵀ、softmax、dropout、PV）', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 100, '字节占全层 70%，但每元素 FLOPs 极低', { size: 9.5 }));
  body.push(cap(52, 118, '两个 matmul 的收缩维只有 head 维 h/a', { size: 9.5 }));
  body.push(cap(52, 146, '重算 FLOPs = 4s²h / 层', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 380, 56, 304, 120, '#aebcd2'));
  body.push(cap(396, 78, '保留：投影与 MLP matmul', { size: 11, weight: '650' }));
  body.push(cap(396, 100, '字节占小头，却是算力大头', { size: 9.5 }));
  body.push(cap(396, 146, '层前向 matmul = 24sh²', { mono: true, size: 10 }));
  body.push(cap(396, 162, '（QKV 6sh² + out 2sh² + MLP 16sh²）', { mono: true, size: 8.5 }));

  body.push(cap(36, 204, '重算 / 层前向 matmul = 4s²h / 24sh² = s/6h（式 4）', { mono: true, size: 10 }));
  body.push(cap(250, 229, 'GPT-3 s=2048,h=12288', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="260" y="218" width="56" height="14" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.7"/>`);
  body.push(cap(324, 229, '2.8%', { mono: true, size: 9.5 }));
  body.push(cap(250, 253, 'MT-NLG s=2048,h=20480', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="260" y="242" width="34" height="14" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.7"/>`);
  body.push(cap(302, 253, '1.7%', { mono: true, size: 9.5 }));
  body.push(cap(36, 276, '条宽按真实比例（占比 × 2000 px）；论文报告 2.7% / 1.6%，差额来自分母另含 attention 本体', { size: 9 }));

  body.push(card(UID, 'ok', 36, 292, 320, 40, '#a9bfa9', '启用条件（式 5）：5as/h > 34', null, { tsize: 11 }));
  body.push(cap(380, 317, 's 越长、h 越窄，selective 越划算', { size: 10 }));
  body.push(cap(36, 352, 'full recompute 付 30–40% 时间；selective 实测 7%，叠 SP 后 4%（22B 逐层实测）', { size: 9.5 }));

  return scene(720, 368, body, { label: 'selective recompute 交易：重算 attention 核心占字节 70% 但 FLOPs 仅 s/6h（GPT-3 2.8%），保留投影与 MLP 算力大头' }).svg();
}

/* ============================================================
 * 1.5 §4（block 0）— naive vs no_sync 双泳道
 * ============================================================ */
function gradAccumNoSync() {
  const UID = 't1e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['op', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['plain', '#f4f0e3', '#ece4d0']]));
  const COLS = [150, 290, 430, 570];
  const CW = 112;

  body.push(cap(36, 26, 'DDP + 梯度累加：no_sync 把 all-reduce 从每 step m 轮压到 1 轮', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 44, '时间 →', { size: 10 }));
  COLS.forEach((cx, i) => body.push(cap(cx, 44, `micro ${i + 1}`, { mono: true, size: 10, anchor: 'middle' })));

  const lane = (y, label, lastOnly) => {
    body.push(cap(88, y + 24, label, { mono: true, size: 11, anchor: 'end', weight: '650' }));
    const cells = COLS.map((cx, i) => {
      const n = node({ id: `${label}${i}`, x: cx - CW / 2, y, w: CW, h: 36 });
      nodes.push(n);
      body.push(card(UID, 'op', cx - CW / 2, y, CW, 36, '#9fb0c6', 'fwd + bwd', null, { tsize: 11 }));
      return n;
    });
    cells.forEach((c, i) => {
      const cx = COLS[i];
      const isAR = !lastOnly || i === COLS.length - 1;
      if (isAR) {
        const ar = node({ id: `${label}ar${i}`, x: cx - 30, y: y + 52, w: 60, h: 26 });
        nodes.push(ar);
        body.push(card(UID, 'seal', cx - 30, y + 52, 60, 26, '#a83228', 'AR', null, { tsize: 11, tcolor: 'var(--paper-raised)' }));
        body.push(edge(c, ar, { nodes, portFrom: c.bottom, portTo: ar.top, pulse: true, dur: 1.2, delay: 0.4 + i * 0.3, uid: UID, eid: `${label}${i}` }));
      } else {
        body.push(`<g class="sig-cell" style="--i:${(0.3 + i * 0.3).toFixed(1)}">` +
          `<rect x="${cx - 34}" y="${y + 52}" width="68" height="26" rx="8" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>` +
          `<text class="dia-cap" x="${cx}" y="${y + 69}" font-size="9.5" text-anchor="middle">hook 关</text></g>`);
      }
    });
    return cells;
  };

  lane(64, 'naive', false);
  lane(174, 'no_sync', true);
  body.push(cap(660, 132, '每 step 4 轮', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(660, 242, '每 step 1 轮', { size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  const fin = node({ id: 'fin', x: 500, y: 282, w: 196, h: 34 });
  nodes.push(fin);
  body.push(card(UID, 'plain', 500, 282, 196, 34, '#c6c0af', 'clip → step → zero_grad', null, { tsize: 11 }));
  body.push(edge([570, 252], fin, { nodes, portTo: fin.top, uid: UID, eid: 'fin', strong: true }));
  body.push(easePulse('M 570 252 C 570 268, 598 268, 598 282', 2.0, 1.4));
  body.push(cap(36, 336, '同步的是「累加完成的全 batch 梯度」—— clip 必须在 all-reduce 之后（2.4 的顺序语义）', { size: 9.5 }));
  body.push(cap(36, 354, 'bf16 梯度 2N bytes（N = 7×10⁹ ≈ 13 GiB）；m = 8 时每 rank 每 step 209 → 26 GiB', { mono: true, size: 9.5 }));

  return scene(720, 368, body, { label: 'naive 每个 micro-batch 都 all-reduce 每 step 4 轮；no_sync 关掉同步 hook 只在最后一个 micro 反向后通信一轮' }).svg();
}

/* ============================================================
 * 1.5 §1（afterHeading）— 累加等价：mean-of-means = 全局平均
 * ============================================================ */
function accumEquivalence() {
  const UID = 't1o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'm 份 micro-batch 平均的平均 = 大 batch 的平均：梯度原地累加，最后更新一次', { size: 12.5, color: 'var(--ink-soft)' }));

  const micros = [];
  for (let i = 0; i < 4; i++) {
    const n = node({ id: `m${i}`, x: 36 + i * 104, y: 64, w: 96, h: 40 });
    nodes.push(n); micros.push(n);
    body.push(card(UID, 'cool', 36 + i * 104, 64, 96, 40, '#aebcd2', `micro ${i + 1}`, 'loss ÷ m', { tsize: 10.5, ssize: 8.5 }));
  }
  body.push(cap(460, 88, '…', { size: 12 }));
  const buf = node({ id: 'buf', x: 36, y: 150, w: 408, h: 44 });
  nodes.push(buf);
  body.push(card(UID, 'warm', 36, 150, 408, 44, '#cbb98d', '.grad 原地累加（+=）', '始终只有一份参数大小的缓冲', { tsize: 12, ssize: 9, mono: false }));
  micros.forEach((m, i) => {
    body.push(edge(m, buf, { nodes, portFrom: m.bottom, portTo: [72 + i * 104, 150], pulse: true, dur: 1.2, delay: i * 0.25, uid: UID, eid: `m${i}` }));
  });

  const big = node({ id: 'big', x: 480, y: 64, w: 204, h: 40 });
  const same = node({ id: 'same', x: 480, y: 150, w: 204, h: 44 });
  nodes.push(big, same);
  body.push(card(UID, 'cool', 480, 64, 204, 40, '#aebcd2', '大 batch 一次反向', 'B 条序列一起', { tsize: 11.5, ssize: 9, mono: false }));
  body.push(card(UID, 'ok', 480, 150, 204, 44, '#a9bfa9', '= ∇ℓ（式 3）', '同一个梯度', { tsize: 12, ssize: 9 }));
  body.push(edge(big, same, { nodes, portFrom: big.bottom, portTo: same.top, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'big' }));
  body.push(edge(buf, same, { nodes, portTo: same.left, uid: UID, eid: 'eq', strong: true }));
  body.push(cap(462, 142, '数学恒等', { size: 9.5, anchor: 'middle' }));

  const place = [
    ['(a) loss 先除 m', 'ok', 36, 180],
    ['(b) 更新前统一除 m', 'cool', 228, 190],
    ['(c) LR 临时除 m（勿用）', 'bad', 430, 254],
  ];
  place.forEach(([t, g, x, w], i) => {
    body.push(`<g class="sig-cell" style="--i:${(0.3 + i * 0.25).toFixed(2)}">${card(UID, g, x, 224, w, 40, g === 'bad' ? '#cf9d92' : g === 'ok' ? '#a9bfa9' : '#aebcd2', t, null, { tsize: 11, mono: false, tcolor: g === 'bad' ? 'var(--seal-deep)' : undefined })}</g>`);
  });
  body.push(cap(36, 286, '1/m 只放一处；漏放 = 梯度放大 m 倍 ≈ LR 放大 m 倍，不抛异常、只改训练语义', { size: 9.5 }));
  body.push(callout(36, 300, 648, '等价三前提：等权（定长 packed）、逐样本独立（无 BatchNorm）、token 定义一致（变长按 n_i 加权）'));

  return scene(720, 340, body, { label: '梯度累加等价：m 个 micro-batch 的 loss 除 m 后反向原地累加进一份 .grad，与大 batch 一次反向同一个梯度；1/m 三种放法只选一处' }).svg();
}

/* ============================================================
 * 1.5 §3（afterHeading）— 裁剪顺序：clip(和) ≠ 和(clip)
 * ============================================================ */
function clipOrder() {
  const UID = 't1p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df'], ['plain', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 26, '裁剪必须作用于累加之后：clip(和) ≠ 和(clip)，逐段裁剪系统性扭曲更新', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'cool', 36, 56, 320, 120, '#aebcd2'));
  body.push(cap(52, 78, '例 1：g1=0.9、g2=−0.9', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(52, 100, '全和 0 → 阈值 1.0 下不动', { size: 9.5 }));
  body.push(cap(52, 118, '逐段以 0.5 裁：0.5 − 0.5 = 0', { size: 9.5 }));
  body.push(cap(52, 140, '侥幸相同', { size: 9.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 380, 56, 304, 120, '#cf9d92'));
  body.push(cap(396, 78, '例 2：g1=2、g2=−0.1', { mono: true, size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(396, 100, '全和 1.9 → 缩到 1.0，方向不变', { size: 9.5 }));
  body.push(cap(396, 118, '逐段裁：1.0 − 0.1 = 0.9', { size: 9.5 }));
  body.push(cap(396, 140, '方向与幅度全错', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  const seq = [
    ['m 个 micro 累加完', 'cool', 36, 150],
    ['（DP：一次 all-reduce）', 'cool', 196, 160],
    ['clip', 'seal', 366, 80],
    ['step()', 'ok', 456, 90],
    ['zero_grad', 'plain', 556, 128],
  ];
  seq.forEach(([t, g, x, w], i) => {
    const n = node({ id: `s${i}`, x, y: 200, w, h: 36 });
    nodes.push(n);
    body.push(card(UID, g, x, 200, w, 36, g === 'seal' ? '#a83228' : g === 'ok' ? '#a9bfa9' : g === 'plain' ? '#c6c0af' : '#aebcd2', t, null, { tsize: 10.5, mono: false, tcolor: g === 'seal' ? 'var(--paper-raised)' : undefined }));
    if (i < 4) {
      body.push(edge(n, node({ id: `s${i + 1}`, x: seq[i + 1][2], y: 200, w: seq[i + 1][3], h: 36 }), { nodes, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `s${i}` }));
    }
  });

  body.push(cap(36, 262, 'unscale 同位置：累加完成之后、clip 之前（1.3）；逐 micro 裁剪不是任何意义上的近似', { size: 9.5 }));
  body.push(callout(36, 278, 648, '优化器计数不感知累加：bias correction / schedule / 日志横轴都按 step() 次数推进，改 m 必联动'));

  return scene(720, 318, body, { label: '裁剪顺序反例：g1=2 g2=−0.1 全和裁到 1.0 方向不变，逐段裁得 0.9 方向幅度全错；正确顺序累加完→clip→step→zero_grad' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/01-computation-graph-and-autograd',
    replacesBlock: 0,
    title: '计算图双联：前向数据流 × 反向梯度流',
    svg: computationGraph,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/01-computation-graph-and-autograd',
    afterHeading: /^## 3\. /,
    title: '两种乘法顺序：物化 Jacobian 128 GiB/层 vs vjp 只传向量',
    svg: vjpOrder,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/01-computation-graph-and-autograd',
    afterHeading: /^## 4\. /,
    title: '模式不对称：前向 n 巡 ≈ 14 年 vs 反向 1 巡 ≈ 0.1 秒',
    svg: modeAsymmetry,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/01-computation-graph-and-autograd',
    afterHeading: /^## 6\. /,
    title: 'autograd 引擎：grad_fn 链 · save 清单 · 就绪调度 · 四 API',
    svg: autogradEngine,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/02-operator-backward',
    replacesBlock: 0,
    title: 'matmul 反向：两次同样形状的 matmul = 2× 前向',
    svg: matmulBackward,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/02-operator-backward',
    afterHeading: /^## 4\. /,
    title: 'softmax-CE 两条路：分步构造 1/p_y 爆炸 vs 融合 p−e_y 有界',
    svg: fusedCeBound,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/02-operator-backward',
    afterHeading: /^## 9\. /,
    title: 'FlashAttention 反向：存 O + 行统计 32 KiB，不存 P 32 MiB',
    svg: faBackwardStore,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/02-operator-backward',
    replacesBlock: 1,
    title: 'fused / chunked CE：logits 永不全量物化',
    svg: fusedChunkedCE,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/03-mixed-precision',
    afterHeading: /^## 1\. /,
    title: '五种浮点格式位布局：指数位买范围、尾数位买精度',
    svg: floatFormats,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/03-mixed-precision',
    replacesBlock: 0,
    title: 'fp16 混合精度环路：scale · unscale · 溢出跳步',
    svg: mixedPrecisionLoop,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/03-mixed-precision',
    afterHeading: /^## 3\. /,
    title: 'loss scaling 可行窗口：2⁻²⁴/g_min ≤ S < 65504/g_max',
    svg: scaleWindow,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/04-gradient-checkpointing',
    afterHeading: /^## 1\. /,
    title: '一层激活字节清单：定长 34 vs T² 项 80（GPT-3 占 70%）',
    svg: activationBytes,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/04-gradient-checkpointing',
    replacesBlock: 0,
    title: '分段 checkpoint：存边界、反向重算即用即弃',
    svg: checkpointTimeline,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/04-gradient-checkpointing',
    afterHeading: /^## 3\. /,
    title: 'selective 的交易：重算 s/6h 的零头算力，省 70% 字节',
    svg: selectiveTrade,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/05-gradient-accumulation',
    afterHeading: /^## 1\. /,
    title: '累加等价：m 份平均的平均 = 大 batch 平均；1/m 只放一处',
    svg: accumEquivalence,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/05-gradient-accumulation',
    afterHeading: /^## 3\. /,
    title: '裁剪顺序：clip(和) ≠ 和(clip)；累加完 → clip → step',
    svg: clipOrder,
  },
  {
    dim: 'training',
    slug: '01-autograd-and-backprop/05-gradient-accumulation',
    replacesBlock: 0,
    title: 'no_sync：all-reduce 从 m 轮/step 压到 1 轮',
    svg: gradAccumNoSync,
  },
];