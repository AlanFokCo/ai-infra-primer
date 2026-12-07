// gpu P3（03-cuda-programming-model）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+缓动脉冲+设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 1.2 / sig-bar --i ≤ 0.6。
// census：3.1 block0 四级层级 / block1 divergence 时序 / block2 调度波次；
//         3.2 block0 backing 映射 / block1 = PTX atom 语法（伪代码，不画）；
//         3.3 block0 stream→work queue / block1 overlap 时序 / block2 graph 三阶段；
//         3.4 block0 occupancy 计算流 / block1 NCU Utilization 堆叠条。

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

// 设计化 callout（取代密集 monospace dump）：朱砂警示 / 纸面沉底说明
const sealCallout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, color: 'var(--seal-deep)' });
const sunkCallout = (x, y, w, text, { h = 26, size = 10, mono = false, weight } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, mono, weight, color: 'var(--ink)' });

/* ============================================================
 * 3.1 §1（block 0）— 四级层级：逻辑总量 vs 物理驻留
 * ============================================================ */
function threadHierarchy() {
  const UID = 'g3a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['grid', '#e9edf2', '#d9e1ea'], ['blk', '#f7edde', '#f0e1c8'], ['warp', '#f4f0e3', '#ece4d0'], ['th', '#ecf2ec', '#dfe9df'], ['sm', '#eef1f4', '#e2e7ec'], ['res', '#c4503f', '#a83288']]));

  body.push(cap(36, 26, '四级层级：65536 blocks × 256 threads = 16777216 个线程，按波次流过 132 个 SM', { size: 12, color: 'var(--ink-soft)' }));

  // 层级链：grid → block → warp → thread（渐变卡，三行：名 / 数量 / 语义）
  const chain = [
    ['grid', 36, 150, 'grid', '65536 blocks', 'block 间无顺序保证'],
    ['blk', 222, 150, 'thread block', '≤1024 线程', '驻留单个 SM'],
    ['warp', 408, 150, 'warp', '32 线程', '硬件发射单位'],
    ['th', 594, 90, 'thread', '1 lane', '独立 PC'],
  ];
  chain.forEach(([g, x, w, name, l1, l2], i) => {
    body.push(gradCard(UID, g, x, 48, w, 76, i === 3 ? '#a9bfa9' : '#c6c0af'));
    body.push(`<text class="dia-title" x="${x + 14}" y="70" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 14}" y="88" font-size="9.5">${l1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 14}" y="106" font-size="8.5" fill="var(--ink-faint)">${l2}</text>`);
  });
  for (let i = 0; i < 3; i++) {
    const a = chain[i], b = chain[i + 1];
    body.push(edge([a[1] + a[2], 86], [b[1], 86], { pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `h${i}` }));
    body.push(arrowHead(b[1], 86, 1, 0));
  }
  body.push(cap(198, 42, '含 ×65536', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(390, 42, '含 ×8 warp', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(576, 42, '含 ×32', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(36, 140, 'block 是驻留与调度的单位、warp 是执行的单位 —— 逻辑线程总数与物理驻留线程数由此拆开', { size: 9.5, color: 'var(--ink-soft)' }));

  // 物理驻留分区
  body.push(zone({ x: 36, y: 154, w: 648, h: 150, label: '物理驻留（教学设定：每线程 32 register、不用 shared → 每 SM 8 blocks、occupancy 1.0）' }));
  body.push(gradCard(UID, 'sm', 52, 184, 280, 104, '#aebcd2'));
  body.push(cap(66, 202, 'SM 0（132 个之一）', { size: 10.5, weight: '650', color: 'var(--ink)' }));
  for (let r = 0; r < 2; r++) {
    for (let c = 0; c < 4; c++) {
      const k = r * 4 + c;
      const n = node({ id: `b${k}`, x: 64 + c * 66, y: 210 + r * 36, w: 60, h: 28, role: 'data', title: `block ${k}`, mono: true, titleSize: 9 });
      nodes.push(n); body.push(n.svg);
    }
  }
  const n1 = node({ id: 'n1', x: 368, y: 184, w: 150, h: 44, role: 'proj', title: '1056 blocks', sub: '132 SM × 8 blocks', mono: true, titleSize: 12.5, subSize: 8.5 });
  const n2 = node({ id: 'n2', x: 368, y: 244, w: 150, h: 44, role: 'proj', title: '8448 warps', sub: '1056 × 8 warps/block', mono: true, titleSize: 12.5, subSize: 8.5 });
  const n3 = node({ id: 'n3', x: 548, y: 214, w: 136, h: 44, role: 'attn', title: '270336', sub: '线程同时驻留', mono: true, titleSize: 14, subSize: 8.5 });
  nodes.push(n1, n2, n3); body.push(n1.svg, n2.svg, n3.svg);
  body.push(edge([332, 236], n1, { nodes, pulse: true, dur: 1.3, delay: 0.9, uid: UID, eid: 'r1' }));
  body.push(arrowHead(n1.left[0], n1.left[1], 1, 0));
  body.push(edge(n1, n2, { nodes, portFrom: n1.bottom, portTo: n2.top, pulse: true, dur: 1.1, delay: 1.3, uid: UID, eid: 'r2' }));
  body.push(arrowHead(n2.top[0], n2.top[1], 0, 1));
  body.push(edge(n2, n3, { nodes, pulse: true, dur: 1.1, delay: 1.7, uid: UID, eid: 'r3' }));
  body.push(arrowHead(n3.left[0], n3.left[1], 1, 0));
  body.push(cap(52, 298, '逻辑总量 524288 warps ÷ 驻留 8448 warps ≈ 62 个波次（§5）—— grid 尺寸是策略，波次调度是机制', { size: 9.5, color: 'var(--ink-soft)' }));

  body.push(sunkCallout(36, 318, 648, '每 block warp 数 = ⌈线程数/32⌉：256 线程 → 8 warps；257 线程 → 9 warps，末 warp 仅 1 个活跃线程、其余 31 个 lane 空转', { size: 9.5 }));
  body.push(sealCallout(36, 352, 648, 'block 不可跨 SM：shared 是每 SM 片上 SRAM、barrier 是 SM 内硬件屏障，跨 SM 两者都失去载体；warp 不是编程对象，是调度粒度的「泄漏」', { size: 9.5 }));
  body.push(cap(36, 396, '索引双射（命题 1）：全局 tid = blockIdx.x·blockDim.x + threadIdx.x，100×256 + 37 = 25637 唯一分解（带余除法）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: '四级层级：grid 含 65536 个 block，block 含 8 个 warp，warp 含 32 线程；物理驻留 132 SM 乘 8 blocks 得 1056 blocks、8448 warps、270336 线程，逻辑总量约 62 个波次' }).svg();
}

/* ============================================================
 * 3.1 §3（block 1）— SIMT divergence：路径串行、被挡住的线程仍占槽
 * ============================================================ */
function simtDivergence() {
  const UID = 'g3b';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0']]));

  body.push(cap(36, 26, '分支分歧：每条被走到的路径各按整 warp 发射一遍，被挡住的线程仍占着发射槽', { size: 12, color: 'var(--ink-soft)' }));

  // 左：两条发射槽的 lane 活跃图（m = 16 示意）
  body.push(zone({ x: 36, y: 48, w: 330, h: 182, label: 'if (cond) 路径 A else 路径 B（m 真 / 32−m 假）' }));
  const laneRow = (y, active, i0) => {
    for (let j = 0; j < 32; j++) {
      const on = active(j);
      const cls = on ? 'dia-mx-hot' : 'dia-mx-off';
      const sig = on ? ` sig-cell" style="--i:${(i0 + j * 0.012).toFixed(2)}` : '';
      body.push(`<rect class="${cls}${sig}" x="${52 + j * 9.6}" y="${y}" width="8" height="16" rx="2"/>`);
    }
  };
  body.push(cap(52, 84, '发射槽 1：路径 A —— m 个线程活跃，其余被挡住', { size: 9.5 }));
  laneRow(92, (j) => j < 16, 0.1);
  body.push(pathPulse('M 52 100 H 358', { dur: 1.6, delay: 0 }));
  body.push(cap(52, 136, '发射槽 2：路径 B —— 32−m 个线程活跃，其余被挡住', { size: 9.5 }));
  laneRow(144, (j) => j >= 16, 0.7);
  body.push(pathPulse('M 52 152 H 358', { dur: 1.6, delay: 0.8 }));
  body.push(cap(52, 186, '两侧串行，共 2 个发射槽', { size: 9.5, weight: '650', color: 'var(--ink)' }));
  body.push(cap(52, 204, '全 warp 同路（m = 32 或 0）：只执行被走到的一侧，1 个发射槽', { size: 9 }));
  body.push(cap(52, 220, '分歧只发生在 warp 内；warp 之间无论同路异路都独立执行', { size: 9 }));

  // 右：D1–D5 案例（槽数条 + 有效吞吐）
  body.push(cap(396, 64, '六个分支案例（c_j 以 warp 指令计，式 3）', { size: 10.5, weight: '650', color: 'var(--ink)' }));
  const cases = [
    ['D1 tid 奇偶 16/16 · 1/1', 2, '1/2'],
    ['D2 tid%32==0 1/31 · 1/1', 2, '1/2'],
    ['D3 warp 同路 32/0', 1, '1'],
    ['D4 1/31 · 代价 10/2', 12, '0.1875'],
    ['D4′ 31/1 · 代价 10/2', 12, '0.8125'],
    ['D5 嵌套二分 8×4 · 1×4', 4, '1/4'],
  ];
  cases.forEach(([lab, slots, eta], i) => {
    const y = 80 + i * 25;
    body.push(cap(396, y + 11, lab, { mono: true, size: 8.5 }));
    body.push(`<rect class="dia-bar dia-bar-${i === 2 ? 'soft' : 'seal'} sig-bar" style="--i:${(i * 0.1).toFixed(1)}" x="540" y="${y}" width="${slots * 8}" height="14" rx="3"/>`);
    body.push(cap(684, y + 11, `η=${eta}`, { mono: true, size: 8.5, anchor: 'end' }));
  });
  body.push(cap(396, 236, '条长 = 发射槽数；D1/D2 同价 —— 槽数只与路径是否非空有关', { size: 8.5 }));

  body.push(sunkCallout(36, 252, 648, '有效吞吐 η = Σ m_j·c_j / (32·Σ c_j)（式 3）；等代价时 η = 1/k，与人数分布无关（命题 2）', { size: 10, mono: true, weight: '650' }));
  body.push(cap(52, 296, 'D2 只分歧 1 个线程照样 1/2：「分歧人数少所以代价小」是错误直觉；D3 把分支粒度提到 warp 级（tid/32），分歧代价清零', { size: 9.5 }));
  body.push(cap(52, 314, '不等代价时分布敏感度回来：D4 0.1875 对 D4′ 0.8125 差 4.33 倍 —— 重路径上的人越多越划算；嵌套深度 d 至多 2^d 条路径', { size: 9.5 }));
  body.push(cap(52, 332, '数据分布定分歧频率：ReLU 形分支 p=0.5 → η≈0.5；p=0.99 → 期望槽 ≈1.275、η≈0.784（按 kernel 聚合算，非逐 warp 期望）', { size: 9.5 }));
  body.push(sealCallout(36, 344, 648, '两类独立损失：分歧折计算槽（本节）、访存不合并折带宽（4.1）—— 按 bound 类型各管一类，不叠加相乘', { size: 9.5 }));

  return scene(720, 384, body, { label: 'SIMT 分歧：路径 A 与路径 B 各占一个发射槽串行执行，被挡住的线程仍占槽；D1 与 D2 等代价同给 η 二分之一，D3 同路一个槽，不等代价 D4 对 D4′ 差 4.33 倍' }).svg();
}

/* ============================================================
 * 3.1 §5（block 2）— block 调度与波次量化
 * ============================================================ */
function blockScheduling() {
  const UID = 'g3c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'block 调度器按空闲容量分发 —— 无顺序保证；65536 blocks = 62 满波 + 尾 64', { size: 12, color: 'var(--ink-soft)' }));

  const grid = node({ id: 'grid', x: 36, y: 52, w: 150, h: 52, role: 'data', title: 'grid', sub: '65536 blocks', mono: true, titleSize: 13, subSize: 9 });
  const sch = node({ id: 'sch', x: 240, y: 52, w: 220, h: 52, role: 'op', title: 'block 调度器（chip 级）', sub: '枚举后分发到有空闲容量的 SM', titleSize: 12, subSize: 8.5 });
  nodes.push(grid, sch); body.push(grid.svg, sch.svg);
  body.push(edge(grid, sch, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'g' }));
  body.push(arrowHead(sch.left[0], sch.left[1], 1, 0));
  body.push(cap(480, 70, '两级调度：chip 级分发 block，', { size: 9.5 }));
  body.push(cap(480, 86, 'SM 级 warp scheduler 发射 warp（1.2）', { size: 9.5 }));
  body.push(cap(480, 102, 'GigaThread 是 Fermi 时代旧名，机制未变、名字退役', { size: 9, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 36, y: 128, w: 648, h: 100, label: '驻留 1056 blocks = 8448 warps（132 SM × 8 blocks/SM）' }));
  const sms = [0, 1, 2, 3].map((k) => {
    const label = k === 2 ? '⋯' : `SM ${k === 3 ? 131 : k} [8 blocks]`;
    const n = node({ id: `sm${k}`, x: 52 + k * 160, y: 158, w: 144, h: 40, role: k === 2 ? 'plain' : 'cache', title: label, mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(sch, [350, 128], { nodes, portFrom: sch.bottom, pulse: true, dur: 1.0, delay: 0.5, uid: UID, eid: 's0', arrow: false }));
  body.push(arrowHead(350, 128, 0, 1));
  body.push(cap(52, 220, 'block 终止 → 腾出 slot/register/shared → 下一 block 补位；装不下至少一个 block 时 kernel 直接 launch 失败（1.2 C5）', { size: 9 }));

  // 波次量化条
  body.push(cap(52, 254, '波次量化：65536 / 1056 = 62.06 → 62 个满波次 + 尾部 64 blocks', { size: 10.5, weight: '650', color: 'var(--ink)' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="272" width="600" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0.5" x="639" y="272" width="6" height="18" rx="2"/>`);
  body.push(pathPulse('M 40 281 H 636', { dur: 2.6, delay: 0.6 }));
  body.push(cap(336, 268, '波次 1（1056）→ 波次 2 → ⋯ → 波次 62', { size: 9, anchor: 'middle' }));
  body.push(cap(642, 268, '尾 64', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(sealCallout(36, 298, 648, '尾波只有 64/1056 ≈ 6.1% 驻留容量在干活，其余 SM 空转等尾 —— grid 尺寸不是驻留容量整数倍时的尾波量化损失', { size: 9.5 }));
  body.push(cap(52, 342, '两条缓解：grid-stride loop 把 block 数压到驻留容量 1056（每线程 ⌈16777216/270336⌉ = 63 次迭代，波次 62→1）；', { size: 9.5 }));
  body.push(cap(52, 360, '或把 grid 尺寸凑成驻留容量的倍数（配置取舍归 3.4 / 11.2）。warp 视角同结果：524288 ÷ 8448 = 62.06', { size: 9.5 }));
  body.push(cap(52, 378, '无顺序保证：不能假设 block 0 先跑、不能按 blockIdx 推断 SM 编号、不能同 kernel 内做 block 间生产者-消费者', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 392, body, { label: 'block 调度：grid 经 chip 级调度器按空闲容量分发到 132 个 SM，驻留 1056 blocks；65536 blocks 走 62 个满波次加尾部 64 blocks，尾波仅 6.1% 容量在干活' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— cooperative groups：共驻留否则死锁
 * ============================================================ */
function coopGridSync() {
  const UID = 'g3k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'grid.sync() 要全部 block 同时驻留：超容量就循环等待死锁（命题 3）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：共驻留成立（1056 = 容量）
  body.push(gradCard(UID, 'ok', 36, 52, 316, 120, '#a9bfa9'));
  body.push(cap(52, 74, '共驻留成立：1056 = 容量', { size: 10.5, weight: '650' }));
  body.push(cap(336, 74, '可 cooperative launch', { mono: true, size: 9, anchor: 'end', color: 'var(--ink-soft)' }));
  const okb = [0, 1, 2, 3].map((k) => {
    const n = node({ id: `ok${k}`, x: 52 + k * 74, y: 92, w: 66, h: 30, role: 'norm', title: `block ${k}`, mono: true, titleSize: 9 });
    nodes.push(n); body.push(n.svg); return n;
  });
  body.push(cap(52, 148, '全部 block 都驻留 → 都能到达 grid.sync() → 一起放行', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 164, 'cudaLaunchCooperativeKernel 启动，block 数 ≤ 共驻留容量', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：超容量死锁（65536 ≫ 1056）
  body.push(gradCard(UID, 'bad', 368, 52, 316, 120, '#cf9d92'));
  body.push(cap(384, 74, '超容量：65536 blocks ≫ 1056', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 74, 'launch 即失败', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  const waitA = node({ id: 'wA', x: 384, y: 92, w: 130, h: 30, role: 'attn', title: '驻留 block：等全部到达', titleSize: 8.5 });
  const waitB = node({ id: 'wB', x: 538, y: 92, w: 130, h: 30, role: 'attn', title: '未驻留 block：等补位', titleSize: 8.5 });
  nodes.push(waitA, waitB); body.push(waitA.svg, waitB.svg);
  const cyc = 'M 449 122 C 449 146, 603 146, 603 122';
  body.push(`<path class="dia-edge dash" d="${cyc}"/>`);
  body.push(easePulse(cyc, 0.6, 2.0));
  body.push(arrowHead(603, 122, 0, -1));
  const cyc2 = 'M 603 92 C 603 78, 449 78, 449 92';
  body.push(`<path class="dia-edge dash" d="${cyc2}"/>`);
  body.push(arrowHead(449, 92, 0, 1));
  body.push(cap(526, 134, '循环等待', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(384, 164, 'API 在 launch 时检查容量，不会跑起来再死锁', { size: 8.5, color: 'var(--ink-faint)' }));

  // 下：三个常用组层级
  body.push(cap(36, 200, 'cooperative groups 三个常用组层级（CUDA 9 引入的显式线程组）：', { size: 10, color: 'var(--ink-soft)' }));
  const groups = [
    ['this_thread_block()', '当前 block 组'],
    ['tiled_partition<32>', '固定尺寸 tile（32 即 warp）'],
    ['this_grid()', '全 grid 组（须共驻留）'],
  ];
  groups.forEach(([api, desc], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'ok', x, 214, 206, 44, '#a9bfa9', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 103}" y="232" text-anchor="middle" font-size="9.5">${api}</text>`);
    body.push(`<text class="dia-sub" x="${x + 103}" y="248" text-anchor="middle" font-size="8.5">${desc}</text>`);
  });

  body.push(sealCallout(36, 276, 648, 'coalesced_threads() 是机会主义组：只返回当下活跃线程、不保证成员稳定，只能作优化提示，不能作正确性依赖的同步单位', { size: 9.5 }));
  body.push(cap(36, 320, 'Hopper thread block cluster 是另一条跨 block 协作路：cluster 内 block 可互访 shared（DSMEM），不要求全 grid 共驻留（kernel 用法归 5.2）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 338, 'warp 原语预告：shuffle/vote 让 32 线程不经 shared 直接交换数据，warp 内归约走 log₂32 = 5 步蝶形（实现归 5.1，mask 语义归 3.2 §4）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 352, body, { label: 'cooperative groups 共驻留：1056 blocks 等于容量可 cooperative launch 全部到达 grid.sync 放行；65536 超容量则驻留者等未驻留者补位、未驻留者等驻留者终止循环等待死锁，API launch 时即检查' }).svg();
}

/* ============================================================
 * 3.2 §1（block 0）— 六地址空间 → 四种物理 backing
 * ============================================================ */
function addressBacking() {
  const UID = 'g3d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '六个逻辑空间、四种物理位置：local 逻辑私有、物理却在 HBM —— 作用域 ≠ 位置', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 250, h: 252, label: '逻辑空间（编程模型）' }));
  const spaces = [
    ['reg', 'register · 每线程'],
    ['sh', 'shared · 每 block'],
    ['loc', 'local · 每线程（逻辑私有）'],
    ['gl', 'global · 全 grid + host'],
    ['ct', 'constant · 每 grid 只读 64 KB'],
    ['tx', 'texture/surface · 只读路径'],
  ].map(([id, title], i) => {
    const n = node({ id, x: 52, y: 74 + i * 37, w: 218, h: 30, role: id === 'loc' ? 'attn' : 'data', title, titleSize: 10.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });

  body.push(zone({ x: 396, y: 48, w: 288, h: 252, label: '物理位置（H100 SXM）' }));
  const rf = node({ id: 'rf', x: 412, y: 74, w: 256, h: 44, role: 'data', title: '片上 RF 256 KB/SM', sub: '执行单元内直接读 · 不算 load 延迟', titleSize: 12, subSize: 8.5 });
  const sram = node({ id: 'sram', x: 412, y: 130, w: 256, h: 44, role: 'cache', title: '片上 SRAM（与 L1 统一 256 KB）', sub: '29.0 cycles [B] · carveout 可配', titleSize: 11.5, subSize: 8.5 });
  const hbm = node({ id: 'hbm', x: 412, y: 186, w: 256, h: 56, role: 'proj', title: 'HBM 80 GB（经 L1/L2）', sub: '全 miss 478.8 cycles [B] · local 恒经 L2（CC 5.x+）', titleSize: 12, subSize: 8 });
  const cc = node({ id: 'cc', x: 412, y: 254, w: 256, h: 34, role: 'plain', title: '+ constant cache · texture cache（只读）', titleSize: 10 });
  nodes.push(rf, sram, hbm, cc); body.push(rf.svg, sram.svg, hbm.svg, cc.svg);

  const links = [[spaces[0], rf, 0], [spaces[1], sram, 0.4], [spaces[2], hbm, 0.8], [spaces[3], hbm, 1.2], [spaces[4], hbm, 1.6], [spaces[5], hbm, 2.0]];
  links.forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: i < 3, dur: 1.4, delay: dl, uid: UID, eid: `l${i}`, dash: i >= 3 }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(292, 152, 'spill', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(292, 164, '（2.3）', { size: 8, anchor: 'middle' }));

  body.push(sunkCallout(36, 314, 648, 'HBM 对 shared 延迟比 478.8/29.0 = 16.5 倍 —— 把 block 协作数据从 global 搬进 shared，延迟缩 16.5 倍（带宽收益归 4.3）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 356, 'constant 64 KB = 16384 个 fp32：warp 全线程读同一地址一次广播；读不同地址按地址数拆分请求；local 每线程上限 512 KB', { size: 9.5 }));
  body.push(sealCallout(36, 368, 648, '只读旁路 ld.global.nc（__ldg / const __restrict__）走非一致缓存，内存模型不适用 —— 数据不得与写并发，读写重叠须程序员保证', { size: 9.5 }));

  return scene(720, 408, body, { label: '六地址空间映射到四种物理位置：register 到片上 RF，shared 到片上 SRAM，local、global、constant、texture 落 HBM 各带专属缓存；HBM 对 shared 延迟比 16.5 倍' }).svg();
}

/* ============================================================
 * 3.2 §2（afterHeading）— scope 五级 + fence 三级 + 排序/可见性
 * ============================================================ */
function fenceScope() {
  const UID = 'g3e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '同步成本随线程距离增长 —— fence 只管排序，可见性须配对（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：scope 五级漏斗
  body.push(zone({ x: 36, y: 48, w: 316, h: 168, label: 'thread_scope 五级（libcu++ enum · 嵌套）' }));
  const scopes = [
    ['system · 本 GPU + host + peer GPU', 284],
    ['device · 本 GPU 全部线程（270336）', 252],
    ['cluster · Hopper thread block cluster', 220],
    ['block · 同一 thread block（256 线程）', 188],
    ['thread · 仅自身', 156],
  ];
  scopes.forEach(([lab, w], i) => {
    const n = node({ id: `sc${i}`, x: 52, y: 72 + i * 26, w, h: 24, role: i === 1 ? 'attn' : 'proj', title: lab, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(52, 210, 'thread ⊂ block ⊂ cluster ⊂ device ⊂ system；选最小够用的 scope', { size: 8.5 }));

  // 右：fence 三级映射
  body.push(zone({ x: 368, y: 48, w: 316, h: 168, label: 'fence 三级 ≡ PTX（sm_70+ membar ≡ fence.sc）' }));
  const fences = [
    ['__threadfence_block()', 'membar.cta ≡ fence.sc.cta'],
    ['__threadfence()', 'membar.gl ≡ fence.sc.gpu'],
    ['__threadfence_system()', 'membar.sys ≡ fence.sc.sys'],
  ];
  fences.forEach(([api, ptx], i) => {
    const y = 76 + i * 40;
    const a = node({ id: `fa${i}`, x: 384, y, w: 140, h: 30, role: 'op', title: api, mono: true, titleSize: 9 });
    const b = node({ id: `fb${i}`, x: 548, y, w: 120, h: 30, role: 'norm', title: ptx, mono: true, titleSize: 7.5 });
    nodes.push(a, b); body.push(a.svg, b.svg);
    body.push(cap(536, y + 19, '≡', { size: 10, anchor: 'middle' }));
  });
  body.push(cap(384, 202, '均 seq_cst · 与访存空间无关（PG 逐字）', { size: 8.5 }));

  // 下：消息传递因果链
  body.push(zone({ x: 36, y: 232, w: 648, h: 104, label: '正确消息传递：排序边 + 同步边合成因果链（命题 1c）' }));
  const steps = [
    ['p0', '写 data = 42', '普通 store'],
    ['p1', '__threadfence()', '排序边'],
    ['p2', 'flag.store(1, release)', '同步边（release 自带排序）'],
    ['p3', 'flag.load(acquire)', '同步边（消费者自旋）'],
    ['p4', '读 data → r == 42', '因果链完整 · 有保证'],
  ].map(([id, title, sub], i) => {
    const n = node({ id, x: 52 + i * 128, y: 262, w: 108, h: 44, role: i === 1 ? 'op' : i === 4 ? 'norm' : 'data', title, sub, mono: i < 4, titleSize: [8.5, 8.5, 7.5, 8, 8.5][i], subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(steps[i + 1].left[0], steps[i + 1].left[1], 1, 0));
  }
  body.push(cap(52, 326, 'fence 单独不构成 happens-before：只有排序边没有同步边，读侧仍可能读旧值；acq_rel fetch_add 一条可替代 fence + relaxed 组合', { size: 9 }));

  body.push(cap(52, 356, 'pre-SM90 cluster scope 自动放宽为 device；device 覆盖 132 SM × 2048 = 270336 线程、block 只 256 —— 差 1056 倍', { size: 9.5 }));
  body.push(cap(52, 374, 'morally strong 三条件：program order 或 strong 操作 scope 互含 + 同一 proxy + 地址完全重叠；冲突而无因果序又非 morally strong = data race', { size: 9 }));
  body.push(sealCallout(36, 386, 648, '正确性的价格：atomic 轮询落 L2 一致点 263.0 cycles ≈ 143.7 ns；命中自己 L1 旧值只要 40.7 cycles —— 快 6.46 倍但错', { size: 9.5 }));

  return scene(720, 426, body, { label: 'scope 五级嵌套与 fence 三级映射：threadfence_block、device、system 对应 membar cta、gl、sys；消息传递链写数据经 fence 与 release store，消费者 acquire load 后读数据有保证' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— 同步原语：barrier + 可见性双语义
 * ============================================================ */
function syncPrimitives() {
  const UID = 'g3l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '__syncthreads() 做两件事：全 block 到达 barrier + 先前访存对 block 内可见', { size: 12, color: 'var(--ink-soft)' }));

  // 左：双语义正确写法
  body.push(gradCard(UID, 'ok', 36, 52, 316, 130, '#a9bfa9'));
  body.push(cap(52, 74, '标准写法：写 shared → 同步 → 读邻居', { size: 10.5, weight: '650' }));
  const s1 = node({ id: 's1', x: 52, y: 90, w: 88, h: 34, role: 'data', title: '写 shared', titleSize: 9.5 });
  const s2 = node({ id: 's2', x: 158, y: 90, w: 88, h: 34, role: 'op', title: '__syncthreads', mono: true, titleSize: 8 });
  const s3 = node({ id: 's3', x: 264, y: 90, w: 72, h: 34, role: 'norm', title: '读邻居', titleSize: 9.5 });
  nodes.push(s1, s2, s3); body.push(s1.svg, s2.svg, s3.svg);
  body.push(edge(s1, s2, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(s2.left[0], s2.left[1], 1, 0));
  body.push(edge(s2, s3, { nodes, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(s3.left[0], s3.left[1], 1, 0));
  body.push(cap(52, 148, '语义① barrier：全 block 线程都到达这一点', { size: 9 }));
  body.push(cap(52, 166, '语义② 可见性：先前 global/shared 写对全 block 可见', { size: 9 }));

  // 右：divergent 分支 hang
  body.push(gradCard(UID, 'bad', 368, 52, 316, 130, '#cf9d92'));
  body.push(cap(384, 74, '放进 divergent 分支 → 全 block 卡死', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  const ifA = node({ id: 'ifA', x: 384, y: 90, w: 130, h: 34, role: 'attn', title: 'if 侧：到达 barrier', titleSize: 8.5 });
  const ifB = node({ id: 'ifB', x: 538, y: 90, w: 130, h: 34, role: 'plain', title: 'else 侧：永不到达', titleSize: 8.5 });
  nodes.push(ifA, ifB); body.push(ifA.svg, ifB.svg);
  body.push(cap(384, 148, '走另一侧的线程永远不到达 → 不是算错，是 hang', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 166, 'barrier 必须放在全 block 一致执行的路径上', { size: 9, color: 'var(--ink-faint)' }));

  // 下：原语总表（渐变行卡）
  body.push(cap(36, 210, '同步原语各管什么（scope / 语义 / 硬件载体）：', { size: 10, color: 'var(--ink-soft)' }));
  const rows = [
    ['__syncthreads()', 'block', 'barrier + 先前访存可见', 'SM 内硬件 barrier'],
    ['__syncwarp(mask)', 'warp（mask 内）', '参与线程间内存排序', 'warp 级汇合'],
    ['__threadfence_block()', 'block', '仅排序（不保证可见）', 'fence.sc.cta'],
    ['grid.sync()', 'grid', '全 grid barrier（须共驻留）', 'cooperative launch'],
    ['mbarrier', 'CTA 子集 / cluster', 'arrive/wait 拆分 + 事务计数', 'shared 对象（4.4）'],
  ];
  rows.forEach(([api, scope, sem, back], i) => {
    const y = 224 + i * 30;
    body.push(gradCard(UID, i === 0 ? 'ok' : 'cool', 36, y, 648, 26, i === 0 ? '#a9bfa9' : '#aebcd2', 6));
    body.push(`<text class="dia-title dia-mono" x="48" y="${y + 17}" font-size="9">${api}</text>`);
    body.push(`<text class="dia-sub" x="230" y="${y + 17}" font-size="8.5">${scope}</text>`);
    body.push(`<text class="dia-sub" x="340" y="${y + 17}" font-size="8.5">${sem}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="672" y="${y + 17}" text-anchor="end" font-size="8">${back}</text>`);
  });

  body.push(sealCallout(36, 384, 648, 'barrier 把分歧代价从 warp 级放大到 block 级：等待时间 = 最慢 warp 到达时间，1 个重路径 warp 让其余 7 个空等（3.1 §4 D4）', { size: 9.5 }));

  return scene(720, 424, body, { label: '同步原语双语义：__syncthreads 是全 block barrier 加先前访存可见，写 shared 经同步读邻居正确；放进 divergent 分支则 else 侧永不到达全 block hang；原语总表列 scope 语义载体' }).svg();
}

/* ============================================================
 * 3.2 §5（afterHeading）— atomic：串行化保不丢更新、顺序未定义致非确定
 * ============================================================ */
function atomicNondeterminism() {
  const UID = 'g3m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, 'atomicAdd 保「不丢更新」，不保「每次同一结果」—— fp32 加法非结合', { size: 12, color: 'var(--ink-soft)' }));

  // 上：同址串行化（顺序未定义）——线程竖排，扇入 L2 一致点
  body.push(zone({ x: 36, y: 48, w: 648, h: 140, label: '同址 atomic：每个 read-modify-write 都发生、串行，但顺序官方未定义' }));
  const threads = [0, 1, 2, 3].map((k) => {
    const n = node({ id: `t${k}`, x: 52, y: 76 + k * 28, w: 120, h: 26, role: 'data', title: `线程 ${k} 的 RMW`, titleSize: 9.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  const l2 = node({ id: 'l2', x: 300, y: 104, w: 368, h: 44, role: 'attn', title: 'L2 一致点：串行化 n 次 RMW（顺序不定）', titleSize: 10 });
  nodes.push(l2); body.push(l2.svg);
  threads.forEach((t, i) => {
    body.push(edge(t, l2, { nodes, pulse: i === 0, dur: 1.3, delay: i * 0.3, uid: UID, eid: `s${i}` }));
  });
  body.push(arrowHead(l2.left[0], l2.left[1], 1, 0));

  // 中：fp32 非结合反例（两种顺序两个结果）
  body.push(gradCard(UID, 'ok', 36, 200, 316, 96, '#a9bfa9'));
  body.push(cap(52, 222, '(a + b) + c', { mono: true, size: 11, weight: '650' }));
  body.push(cap(336, 222, '= 1', { mono: true, size: 12, anchor: 'end', color: 'var(--ink-soft)', weight: '650' }));
  body.push(cap(52, 244, 'a=1e8, b=−1e8, c=1：先抵消再加 1', { size: 9 }));
  body.push(cap(52, 264, '1e8 − 1e8 = 0，0 + 1 = 1', { mono: true, size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 284, '加数 1 保住', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 200, 316, 96, '#cf9d92'));
  body.push(cap(384, 222, 'a + (b + c)', { mono: true, size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 222, '= 0', { mono: true, size: 12, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 244, 'b + c = −99999999，该量级 ulp = 8', { size: 9 }));
  body.push(cap(384, 264, '舍入回 −1e8，加数 1 被整个吞掉', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 284, '顺序累加 1 到 2^24 后停住（ulp 变 2）', { size: 9, color: 'var(--ink-faint)' }));

  // 下：histogram 两阶段节省
  body.push(cap(36, 322, 'histogram 两阶段：把「每元素一次远端 RMW」换成「片上 RMW + 每 block 每 bin 一次远端 RMW」', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 351, '直接法', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0" x="160" y="340" width="440" height="16" rx="3"/>`);
  body.push(cap(608, 351, '16777216 次 L2 RMW', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(150, 377, '两阶段', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft sig-bar" style="--i:0.2" x="160" y="366" width="7.1" height="16" rx="3"/>`);
  body.push(cap(176, 377, '270336 次（1056 blocks × 256 bins）', { mono: true, size: 9 }));
  body.push(sunkCallout(36, 392, 648, '节省因子 ρ = n_vec / (n_blk·n_bins) = 16777216/270336 = 62.06 —— 等于每线程平均元素数（式 2）', { size: 9.5, mono: true, weight: '650' }));
  body.push(sealCallout(36, 426, 648, 'global atomic 落 L2（263.0 cycles）对 shared atomic 片上（29.0）= 9.07 倍；scope 选小一级延迟缩 9 倍，但同址串行化封顶吞吐', { size: 9.5 }));

  return scene(720, 466, body, { label: 'atomic 非确定性：同址 RMW 串行但顺序未定义，fp32 非结合使 (a+b)+c=1 对 a+(b+c)=0；histogram 两阶段把 16777216 次远端 RMW 降到 270336 次节省 62.06 倍，global 对 shared atomic 延迟差 9.07 倍' }).svg();
}

/* ============================================================
 * 3.2 §6（afterHeading）— unified memory：page fault 三步 + 迁移带宽下界
 * ============================================================ */
function umMigration() {
  const UID = 'g3n';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, 'cudaMallocManaged 的代价藏在缺页里：三步串行迁移，带宽下界不可省', { size: 12, color: 'var(--ink-soft)' }));

  // page fault 三步链
  body.push(zone({ x: 36, y: 48, w: 648, h: 96, label: '一次 page fault 的三步（software-coherent 系统，工作量 ∝ 页大小）' }));
  const steps = [
    ['f0', 'owner 页表失效', '原处理器不能再访问'],
    ['f1', 'requester 页表建立', '请求处理器可以访问'],
    ['f2', '物理页拷贝迁移', '工作量与页大小成正比'],
  ].map(([id, title, sub], i) => {
    const n = node({ id, x: 52 + i * 212, y: 80, w: 192, h: 48, role: i === 2 ? 'attn' : 'data', title, sub, titleSize: 11, subSize: 8.5 });
    nodes.push(n); body.push(n.svg); return n;
  });
  for (let i = 0; i < 2; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, pulse: true, dur: 1.2, delay: i * 0.4, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(steps[i + 1].left[0], steps[i + 1].left[1], 1, 0));
  }

  // 迁移带宽核算（生长条）
  body.push(cap(36, 172, '迁移时间下界 = 总字节 ÷ 互连带宽（PCIe Gen5 x16 理论单向 64 GB/s）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 201, '2 MiB 单页', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm sig-bar" style="--i:0" x="160" y="190" width="41" height="16" rx="3"/>`);
  body.push(cap(209, 201, '32.768 μs（式 3）', { mono: true, size: 9.5 }));
  body.push(cap(150, 227, '1 GiB（512 页）', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0.2" x="160" y="216" width="420" height="16" rx="3"/>`);
  body.push(cap(588, 227, '16.777 ms（式 4）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sunkCallout(36, 248, 648, '带宽项（物理拷贝）不可省；fault 处理开销（页表操作与中断）按页计、可预取摊销 —— 两者分清', { size: 9.5 }));

  // demand fault vs prefetch
  body.push(gradCard(UID, 'seal', 36, 288, 316, 84, '#a83228'));
  body.push(cap(52, 310, 'demand fault：计算停等', { size: 10.5, weight: '650', color: 'var(--paper-raised)' }));
  body.push(cap(52, 330, '首次 touch 按页触发，三步串行', { size: 9, color: 'var(--paper-raised)' }));
  body.push(cap(52, 348, '暴露在关键路径上', { size: 9, color: 'var(--paper-raised)' }));
  body.push(gradCard(UID, 'cool', 368, 288, 316, 84, '#9fb0c6'));
  body.push(cap(384, 310, 'prefetch：与计算重叠', { size: 10.5, weight: '650' }));
  body.push(cap(384, 330, 'cudaMemPrefetchAsync 批量预取', { size: 9 }));
  body.push(cap(384, 348, 'cudaMemAdvise 定首选位置', { size: 9 }));

  body.push(sealCallout(36, 388, 648, '预取不改变式 (4) 带宽下界，改变的是「谁在等」：把迁移从关键路径挪走；热 buffer 预取，或干脆显式 cudaMalloc + 拷贝', { size: 9.5 }));
  body.push(cap(36, 432, 'cudaMallocAsync 内存池：指针同步确定、可用性按 stream 序、free 还池摊销驱动开销（default pool 不可迁移）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 446, body, { label: 'unified memory 缺页三步：owner 页表失效、requester 页表建立、物理页拷贝迁移；2 MiB 单页 32.768 微秒、1 GiB 下界 16.777 毫秒；demand fault 计算停等对 prefetch 与计算重叠，预取不改带宽下界只改谁在等' }).svg();
}

/* ============================================================
 * 3.3 §2（block 0）— stream → work queue 假依赖
 * ============================================================ */
function streamQueue() {
  const UID = 'g3f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'stream 是编程对象、work queue 是物理载体（默认 8 条）—— 共享队列强加假依赖', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 200, h: 210, label: '编程对象（stream）' }));
  const streams = [0, 1, 2].map((i) => {
    const n = node({ id: `st${i}`, x: 52, y: 76 + i * 38, w: 168, h: 28, role: 'data', title: `stream ${i + 1}`, mono: true, titleSize: 10.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(cap(136, 196, '⋮', { size: 11, anchor: 'middle' }));
  const st9 = node({ id: 'st9', x: 52, y: 208, w: 168, h: 28, role: 'attn', title: 'stream 9（超出 8 条）', mono: true, titleSize: 9.5 });
  nodes.push(st9); body.push(st9.svg);

  body.push(zone({ x: 280, y: 48, w: 180, h: 210, label: '物理载体（默认 8 条）' }));
  const q0 = node({ id: 'q0', x: 296, y: 96, w: 148, h: 40, role: 'op', title: 'work queue 0', mono: true, titleSize: 11 });
  const q7 = node({ id: 'q7', x: 296, y: 196, w: 148, h: 40, role: 'op', title: 'work queue 7', mono: true, titleSize: 11 });
  nodes.push(q0, q7); body.push(q0.svg, q7.svg);
  body.push(cap(370, 168, '⋮', { size: 11, anchor: 'middle' }));

  const sm = node({ id: 'sm', x: 508, y: 76, w: 176, h: 44, role: 'attn', title: 'SM（kernel）', sub: 'block 调度器按容量分发', titleSize: 12, subSize: 8.5 });
  const ce = node({ id: 'ce', x: 508, y: 176, w: 176, h: 44, role: 'cache', title: 'copy engine（memcpy）', sub: '独立 DMA · 不占 SM', titleSize: 11, subSize: 8.5 });
  nodes.push(sm, ce); body.push(sm.svg, ce.svg);

  streams.forEach((s, i) => {
    body.push(edge(s, q0, { nodes, pulse: i === 1, dur: 1.3, delay: i * 0.3, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(q0.left[0], q0.left[1], 1, 0));
  });
  body.push(edge(st9, q0, { nodes, portFrom: st9.right, portTo: [296, 126], dash: true, uid: UID, eid: 's9' }));
  body.push(cap(258, 236, '共 queue', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(q0, sm, { nodes, pulse: true, dur: 1.3, delay: 1.0, uid: UID, eid: 'k' }));
  body.push(arrowHead(sm.left[0], sm.left[1], 1, 0));
  body.push(edge(q0, ce, { nodes, portFrom: q0.right, portTo: ce.left, pulse: true, dur: 1.3, delay: 1.4, uid: UID, eid: 'c' }));
  body.push(arrowHead(ce.left[0], ce.left[1], 1, 0));
  body.push(cap(508, 148, '共享队列 → 假依赖 → 串行', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(52, 282, 'CUDA_DEVICE_MAX_CONNECTIONS：1–32、默认 8；CC 8.0+ 另有 CUDA_DEVICE_MAX_COPY_CONNECTIONS 设拷贝队列', { mono: true, size: 9 }));
  body.push(cap(52, 300, 'stream 数超过 work queue 数时多条 stream 共享同一队列，本可并行的操作被队列内顺序串行化', { size: 9.5 }));
  body.push(sealCallout(36, 312, 648, '「stream 数」≠「并发度」：独立任务映射到同一 workqueue 可能引入假依赖 → 串行（PG 逐字）', { size: 9.5 }));
  body.push(cap(52, 356, 'NULL stream 隐式同步：两非默认 stream 间夹默认 stream 操作即串行 —— 出路 NonBlocking / per-thread default', { size: 9.5 }));
  body.push(cap(52, 374, 'stream 内有序、stream 间无序：同 stream「H2D → kernel」无需显式同步；跨 stream 顺序要 event（§3）', { size: 9.5 }));

  return scene(720, 388, body, { label: 'stream 映射到有限 work queue：三条 stream 共享 queue 0，超出的 stream 9 也与之共队列引入假依赖；queue 通往 SM 与 copy engine，默认八条队列' }).svg();
}

/* ============================================================
 * 3.3 §3（afterHeading）— event：GPU 时间戳 + fork/join 跨 stream 依赖
 * ============================================================ */
function eventDependency() {
  const UID = 'g3o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'event 是插入 stream 的完成标记：记 GPU 时间戳，也做跨 stream 依赖的边', { size: 12, color: 'var(--ink-soft)' }));

  // 上：计时（两个时间戳之差）
  body.push(zone({ x: 36, y: 48, w: 648, h: 86, label: '计时：cudaEventElapsedTime = 两个 GPU 时间戳之差（不含 CPU 提交开销）' }));
  const tl = `<line class="dia-edge strong" x1="60" y1="98" x2="660" y2="98"/>`;
  body.push(tl);
  const ev = (x, lab, sub) => {
    body.push(`<circle cx="${x}" cy="98" r="5" fill="var(--seal)"/>`);
    body.push(cap(x, 84, lab, { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
    body.push(cap(x, 120, sub, { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  };
  ev(120, 'start', 'cudaEventRecord');
  ev(400, 'kernel', 'GPU 执行');
  ev(600, 'stop', 'cudaEventRecord');
  body.push(`<rect class="dia-bar dia-bar-soft" x="120" y="92" width="480" height="12" rx="3" opacity="0.5"/>`);
  body.push(pathPulse('M 120 98 H 600', { dur: 2.2, delay: 0 }));

  // 下：fork/join 跨 stream 依赖
  body.push(zone({ x: 36, y: 150, w: 648, h: 150, label: 'fork/join：A record event → B wait 该 event → B 后续推迟到 event 完成' }));
  const sa = node({ id: 'sa', x: 52, y: 184, w: 150, h: 36, role: 'data', title: 'stream A', mono: true, titleSize: 10.5 });
  const sb = node({ id: 'sb', x: 52, y: 244, w: 150, h: 36, role: 'data', title: 'stream B', mono: true, titleSize: 10.5 });
  const e1 = node({ id: 'e1', x: 250, y: 184, w: 120, h: 36, role: 'op', title: 'record e1', mono: true, titleSize: 9.5 });
  const w1 = node({ id: 'w1', x: 250, y: 244, w: 120, h: 36, role: 'op', title: 'wait e1', mono: true, titleSize: 9.5 });
  const kb = node({ id: 'kb', x: 420, y: 244, w: 120, h: 36, role: 'attn', title: 'kernel_B', mono: true, titleSize: 9.5 });
  const e2 = node({ id: 'e2', x: 560, y: 244, w: 108, h: 36, role: 'op', title: 'record e2 → A wait', mono: true, titleSize: 7.5 });
  nodes.push(sa, sb, e1, w1, kb, e2); body.push(sa.svg, sb.svg, e1.svg, w1.svg, kb.svg, e2.svg);
  body.push(edge(sa, e1, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(e1.left[0], e1.left[1], 1, 0));
  body.push(edge(e1, w1, { nodes, portFrom: e1.bottom, portTo: w1.top, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'x' }));
  body.push(arrowHead(w1.top[0], w1.top[1], 0, 1));
  body.push(edge(sb, w1, { nodes, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'b' }));
  body.push(arrowHead(w1.left[0], w1.left[1], 1, 0));
  body.push(edge(w1, kb, { nodes, pulse: true, dur: 1.1, delay: 0.8, uid: UID, eid: 'k' }));
  body.push(arrowHead(kb.left[0], kb.left[1], 1, 0));
  body.push(edge(kb, e2, { nodes, pulse: true, dur: 1.1, delay: 1.2, uid: UID, eid: 'j' }));
  body.push(arrowHead(e2.left[0], e2.left[1], 1, 0));
  body.push(cap(310, 232, '依赖边', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 316, 648, 'wait 一个从未 record 的 event 是空操作（恒返回成功）—— 依赖边静默缺失不报错；record 必须先于 wait 提交', { size: 9.5 }));
  body.push(cap(36, 360, '纯依赖用途建议关计时（cudaEventDisableTiming）：计时信息有成本；event 还是 graph capture 的依赖边载体（§5）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 374, body, { label: 'event 计时与依赖：start 与 stop 两个 GPU 时间戳之差量 kernel 执行不含 CPU 提交；fork/join 中 stream A record e1、stream B wait e1 后 kernel_B 推迟到 e1 完成，再 record e2 让 A wait 形成 join' }).svg();
}

/* ============================================================
 * 3.3 §4（block 1）— copy-compute 三资源流水时序
 * ============================================================ */
function overlapTimeline() {
  const UID = 'g3g';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '三资源流水：H2D 引擎 / SM / D2H 引擎各自独立 —— 瓶颈 H2D 封顶稳态', { size: 12, color: 'var(--ink-soft)' }));

  // 串行面板（按时间比例：500 px / 3205.79 μs）
  body.push(zone({ x: 36, y: 48, w: 648, h: 112, label: '串行：τ_seq = 8 × (262.144 + 7.508 + 131.072) = 3205.79 μs' }));
  const S1 = 500 / 3205.79;
  body.push(cap(140, 92, 'copy 引擎', { size: 9, anchor: 'end' }));
  body.push(cap(140, 118, 'SM', { size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="150" y="80" width="${(2097.152 * S1).toFixed(1)}" height="16" rx="3"/>`);
  body.push(cap(150 + 2097.152 * S1 / 2, 92, 'H2D（全部）2097.152 μs', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink)' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="${(150 + 2157.214 * S1).toFixed(1)}" y="80" width="${(1048.576 * S1).toFixed(1)}" height="16" rx="3"/>`);
  body.push(cap(150 + 2157.214 * S1 + 1048.576 * S1 / 2, 92, 'D2H（全部）1048.576 μs', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink)' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="${(150 + 2097.152 * S1).toFixed(1)}" y="106" width="${(60.062 * S1).toFixed(1)}" height="16" rx="2"/>`);
  body.push(`<line class="dia-edge" x1="${(150 + 2157.214 * S1).toFixed(1)}" y1="114" x2="${(150 + 2157.214 * S1 + 8).toFixed(1)}" y2="114"/>`);
  body.push(cap(150 + 2157.214 * S1 + 12, 118, 'kernel 60.062 μs · 占端到端 1.9%', { size: 8.5 }));
  body.push(`<line class="dia-edge strong" x1="150" y1="138" x2="650" y2="138"/>`);
  [[0, '0'], [1000, '1000'], [2000, '2000'], [3000, '3000 μs']].forEach(([t, lab]) => {
    const x = 150 + t * S1;
    body.push(`<line class="dia-edge" x1="${x.toFixed(1)}" y1="133" x2="${x.toFixed(1)}" y2="143"/>`);
    body.push(cap(x, 154, lab, { mono: true, size: 8, anchor: 'middle' }));
  });

  // 流水面板（按时间比例：500 px / 2235.73 μs）
  body.push(zone({ x: 36, y: 176, w: 648, h: 136, label: '三资源流水（双 copy engine，8 chunks 错开）：τ_pipe = 400.724 + 7×262.144 = 2235.73 μs' }));
  const S2 = 500 / 2235.73;
  const cw = 262.144 * S2;
  body.push(cap(140, 218, 'H2D 引擎', { size: 9, anchor: 'end' }));
  body.push(cap(140, 250, 'SM', { size: 9, anchor: 'end' }));
  body.push(cap(140, 278, 'D2H 引擎', { size: 9, anchor: 'end' }));
  for (let i = 0; i < 8; i++) {
    body.push(`<rect class="dia-bar dia-bar-warm" x="${(150 + i * cw).toFixed(1)}" y="206" width="${(cw - 0.8).toFixed(1)}" height="16" rx="3"/>`);
    body.push(cap(150 + i * cw + cw / 2, 218, `c${i + 1}`, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink)' }));
    body.push(`<rect class="dia-bar dia-bar-seal" x="${(150 + (i + 1) * cw).toFixed(1)}" y="238" width="2.6" height="16" rx="1"/>`);
    const dx = 150 + cw + 7.508 * S2 + i * cw;
    body.push(`<rect class="dia-bar dia-bar-soft" x="${dx.toFixed(1)}" y="266" width="${(131.072 * S2 - 0.8).toFixed(1)}" height="16" rx="3"/>`);
    body.push(cap(dx + 131.072 * S2 / 2, 278, `d${i + 1}`, { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink)' }));
  }
  body.push(cap(212, 234, 'k1…k8 各 7.508 μs —— 计算藏进 H2D 背后（稳态由最慢阶段 H2D 封顶）', { size: 8.5 }));
  body.push(pathPulse('M 152 214 H 618', { dur: 2.4, delay: 0 }));
  body.push(pathPulse('M 210 246 H 618', { dur: 2.4, delay: 0.6 }));
  body.push(pathPulse('M 212 274 H 648', { dur: 2.4, delay: 1.2 }));
  body.push(`<line class="dia-edge strong" x1="150" y1="296" x2="650" y2="296"/>`);
  [[0, '0'], [500, '500'], [1000, '1000'], [1500, '1500'], [2000, '2000 μs']].forEach(([t, lab]) => {
    const x = 150 + t * S2;
    body.push(`<line class="dia-edge" x1="${x.toFixed(1)}" y1="291" x2="${x.toFixed(1)}" y2="301"/>`);
    body.push(cap(x, 310, lab, { mono: true, size: 8, anchor: 'middle' }));
  });

  body.push(cap(52, 336, '每 chunk（8 份、各 2097152 元素）：m_in 16 MiB → 262.144 μs；m_out 8 MiB → 131.072 μs；m_comp 24 MiB → 7.508 μs（式 1）', { mono: true, size: 9 }));
  body.push(sunkCallout(36, 348, 648, '节省 Δτ = 7×(400.724−262.144) = 970.06 μs（30.3%）；加速 1.434，渐近上界 Σ/max = 1.529 —— 不是 3（H2D 占 Σ 65%）', { size: 9.5, weight: '650' }));
  body.push(cap(52, 392, '单 copy engine：拷贝忙碌 3145.73 μs 是下界，节省至多 60.06 μs（1.9%）= 全部 kernel 时间；双引擎 970 μs，差 16 倍', { size: 9.5 }));
  body.push(sealCallout(36, 404, 648, 'overlap 三条件：asyncEngineCount > 0 + page-locked + 不同非默认 stream；pageable 静默退化为同步', { size: 9.5 }));

  return scene(720, 444, body, { label: 'copy-compute 重叠时序：串行 3.206 ms，H2D 全部、kernel、D2H 全部顺序执行；三资源流水八个 chunk 错开，H2D 引擎连续、SM 计算细条藏在其后、D2H 引擎排空，总时间 2.236 ms，加速 1.434' }).svg();
}

/* ============================================================
 * 3.3 §5（block 2）— CUDA Graph 三阶段 + launch 摊销
 * ============================================================ */
function graphAmortize() {
  const UID = 'g3h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'CUDA Graph 把定义与执行分离：实例化一次预建工作描述符，重放摊掉固定提交开销', { size: 12, color: 'var(--ink-soft)' }));

  const stages = [
    ['def', 36, 200, 'definition（定义）', 'stream capture / graph API · 只录不跑'],
    ['inst', 268, 200, 'instantiation（实例化）', 'cudaGraphInstantiate · 预建全部工作描述符'],
    ['exec', 500, 184, 'execution（执行）', 'cudaGraphLaunch × n_rep · 整张 DAG 一次'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 52, w, h: 60, role: id === 'inst' ? 'attn' : 'proj', title, sub, titleSize: 12, subSize: id === 'exec' ? 7.5 : 8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(stages[0], stages[1], { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(stages[1].left[0], stages[1].left[1], 1, 0));
  body.push(edge(stages[1], stages[2], { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'b' }));
  body.push(arrowHead(stages[2].left[0], stages[2].left[1], 1, 0));
  body.push(cap(136, 132, 'capture 期间 launch 只录不跑（PG 逐字）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(368, 132, '一次性 t_inst ≈ 400 μs', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(592, 132, '每次 t_graph ≈ 3.4 μs', { mono: true, size: 9.5, anchor: 'middle' }));

  body.push(cap(52, 170, '每 kernel 暴露开销三档（blog V100 / CUDA 10.1 实测 · 绝对值随硬件世代漂移，~μs 量级）', { size: 10 }));
  [['sync 9.6 − 2.9', 6.7, 'seal'], ['async 3.8 − 2.9', 0.9, 'warm'], ['graph 3.4 − 2.9', 0.5, 'ink']].forEach(([lab, v, tone], i) => {
    const y = 184 + i * 28;
    body.push(cap(240, y + 12, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="250" y="${y}" width="${v * 40}" height="16" rx="3"/>`);
    body.push(cap(250 + v * 40 + 8, y + 12, `${v} μs`, { mono: true, size: 9.5 }));
  });
  body.push(cap(250, 278, 'kernel 执行本身 2.9 μs（数组 500000 元素、512 threads/block）；暴露开销 = 每 kernel 总时间 − 执行时间', { size: 9 }));

  body.push(sunkCallout(36, 292, 648, '盈亏平衡（命题 2）：n_rep* = t_inst/(n_kernel·t_launch − t_graph) = 400/0.4 = 1000 次；20000 次 → 0.02 μs/kernel', { size: 9.5, mono: true, weight: '650' }));
  body.push(cap(52, 336, '引擎侧（inference 3.4）：330 kernel/步 × 5 μs = 1.65 ms，graph 省 ≈1.645 ms/步 —— 平衡 ≪ 1 次重放，decode 第一步就赚', { size: 9.5 }));
  body.push(cap(52, 354, '首次 launch 慢约 33%：映射在 launch 时才做，cudaGraphUpload 挪到预热；拓扑变更须重实例化，参数变更走 update', { size: 9.5 }));
  body.push(sealCallout(36, 366, 648, '静态三要求：指针/shape/grid/kernel 序列固定；内容动态合法（replay 读当前值）；cross-stream 须 rejoin origin', { size: 9.5 }));

  return scene(720, 406, body, { label: 'CUDA Graph 三阶段：定义只录不跑，实例化一次性四百微秒预建工作描述符，执行每次三点四微秒；暴露开销 sync 6.7、async 0.9、graph 0.5 微秒，盈亏平衡一千次重放' }).svg();
}

/* ============================================================
 * 3.4 §2（block 0）— occupancy 精确计算流（粒度修正 → 四约束 min）
 * ============================================================ */
function occupancyFlow() {
  const UID = 'g3i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '从物理上界到精确计算：register 按 warp 取整、shared 按 128 B 取整 + 1 KB 预留', { size: 12, color: 'var(--ink-soft)' }));

  const use = node({ id: 'use', x: 36, y: 52, w: 280, h: 56, role: 'data', title: 'kernel 资源用量', sub: '--resource-usage / -Xptxas -v → R_th, S_sh, threads_block', titleSize: 12.5, subSize: 7.5 });
  const inv = node({ id: 'inv', x: 404, y: 52, w: 280, h: 56, role: 'cache', title: '硬件库存（1.2 §1）', sub: 'device properties / arch_traits → R_file, S_total, W_slots', titleSize: 12.5, subSize: 7.5 });
  const gran = node({ id: 'gran', x: 180, y: 140, w: 360, h: 48, role: 'op', title: '粒度修正（只增不减）', sub: 'R_blk warp 粒度向上取整 · S_alloc = ⌈S_sh/128⌉×128 + 1024 B', mono: true, titleSize: 12, subSize: 8.5 });
  const mn = node({ id: 'mn', x: 180, y: 216, w: 360, h: 56, role: 'attn', title: '式 (1) 四约束取 min → b_act', sub: 'min(32, ⌊64/w_b⌋, ⌊65536/R_blk⌋, ⌊233472/S_alloc⌋)', mono: true, titleSize: 12.5, subSize: 9 });
  const wa = node({ id: 'wa', x: 180, y: 300, w: 170, h: 44, role: 'proj', title: '式 (2) W_active', sub: '= b_act · w_b', mono: true, titleSize: 11.5, subSize: 9 });
  const oc = node({ id: 'oc', x: 370, y: 300, w: 170, h: 44, role: 'attn', title: '式 (3) O', sub: '= W_active / 64', mono: true, titleSize: 12.5, subSize: 9 });
  const api = node({ id: 'api', x: 560, y: 216, w: 124, h: 56, role: 'norm', title: 'occupancy API', sub: '权威精确值', titleSize: 11, subSize: 8.5 });
  nodes.push(use, inv, gran, mn, wa, oc, api);
  body.push(use.svg, inv.svg, gran.svg, mn.svg, wa.svg, oc.svg, api.svg);

  body.push(edge(use, gran, { nodes, portFrom: use.bottom, portTo: gran.top, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'u' }));
  body.push(edge(inv, gran, { nodes, portFrom: inv.bottom, portTo: gran.top, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'i' }));
  body.push(arrowHead(gran.top[0], gran.top[1], 0, 1));
  body.push(edge(gran, mn, { nodes, portFrom: gran.bottom, portTo: mn.top, pulse: true, dur: 1.1, delay: 0.7, uid: UID, eid: 'g' }));
  body.push(arrowHead(mn.top[0], mn.top[1], 0, 1));
  body.push(edge(mn, wa, { nodes, portFrom: mn.bottom, portTo: wa.top, pulse: true, dur: 1.1, delay: 1.1, uid: UID, eid: 'w' }));
  body.push(arrowHead(wa.top[0], wa.top[1], 0, 1));
  body.push(edge(wa, oc, { nodes, pulse: true, dur: 1.1, delay: 1.5, uid: UID, eid: 'o' }));
  body.push(arrowHead(oc.left[0], oc.left[1], 1, 0));
  body.push(edge(api, mn, { nodes, portFrom: api.left, portTo: mn.right, dash: true, uid: UID, eid: 'a' }));
  body.push(arrowHead(mn.right[0], mn.right[1], -1, 0));
  body.push(cap(622, 290, 'cudaOccupancyMaxActive', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(622, 302, 'BlocksPerMultiprocessor', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(622, 316, '内含各架构分配粒度规则', { size: 8, anchor: 'middle' }));
  body.push(cap(52, 306, '配套：MaxPotential', { mono: true, size: 7.5 }));
  body.push(cap(52, 318, 'BlockSize 反解配置；', { size: 7.5 }));
  body.push(cap(52, 330, 'MaxActiveClusters（4.4）', { mono: true, size: 7.5 }));

  body.push(cap(52, 356, '最小实例（3.1 基线）：256 线程、R_th = 32、S_sh = 0 → min(32, 8, ⌊65536/8192⌋ = 8, ∞) = 8 blocks，W_active = 64，O = 1.0', { mono: true, size: 9 }));
  body.push(cap(52, 374, '官方算例（CC 10.0 库存 = CC 9.0）：768 线程 → 2 blocks 75%（warp 绑定）；32 线程 → 32 blocks 50%（slot 绑定）；100 KB shared → 2 blocks', { size: 8.5 }));
  body.push(cap(52, 392, 'CC 9.0 register 分配单位未逐字披露：手算给理想上界、精确值以 API 为准；CC 7.0 例 37 regs × 320 线程手算 5 对官方 4', { size: 9 }));
  body.push(sealCallout(36, 404, 648, 'b_act ≤ B_max（1.2 命题 3 方向）：取整只增占用 —— 式 (1) 从理想上界往下修，不会往上修', { size: 9.5 }));

  return scene(720, 444, body, { label: 'occupancy 精确计算流：kernel 资源用量与硬件库存经粒度修正，四约束取 min 得 b_act，乘 warps 每 block 得 W_active，除 64 得 occupancy；occupancy API 内含各架构粒度给权威精确值' }).svg();
}

/* ============================================================
 * 3.4 §3（afterHeading）— register 悬崖 + launch_bounds 目标区间
 * ============================================================ */
function registerCliff() {
  const UID = 'g3p';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 26, '一个 register 的悬崖：64 → 65 regs，occupancy 从 50% 掉到 25%', { size: 12, color: 'var(--ink-soft)' }));

  // 悬崖对比（CC 6.x，512 threads/block）
  body.push(gradCard(UID, 'ok', 36, 52, 316, 104, '#a9bfa9'));
  body.push(cap(52, 74, '64 regs/thread × 512 线程', { size: 10.5, weight: '650' }));
  body.push(cap(336, 74, '2 blocks · 50%', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(52, 96, '2×512×64 = 65536，恰好占满 register file', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft sig-bar" style="--i:0" x="52" y="108" width="284" height="16" rx="3"/>`);
  body.push(cap(52, 142, '32 warps 驻留，occupancy 0.5', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'bad', 368, 52, 316, 104, '#cf9d92'));
  body.push(cap(384, 74, '65 regs/thread × 512 线程', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(668, 74, '1 block · 25%', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(384, 96, '2×512×65 = 66560 > 65536，装不下 2 block', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0.2" x="384" y="108" width="142" height="16" rx="3"/>`);
  body.push(cap(384, 142, 'register 需求涨 1.6%，occupancy 掉一半', { size: 9, color: 'var(--seal-deep)' }));

  // launch_bounds 目标区间
  body.push(cap(36, 184, 'launch_bounds 给编译器一个目标区间，不是只压不抬：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(sunkCallout(36, 198, 648, 'L_reg = ⌊R_file / (minBlocks·maxThreads)⌋（式 4）；__launch_bounds__(256, 4) → ⌊65536/1024⌋ = 64 regs/thread', { size: 9.5, mono: true, weight: '650' }));
  const dirs = [
    ['超上限 → 压', '减 register 到 ≤ L，通常 spill 增多 / 指令增多', 'bad'],
    ['低于上限且双参齐备 → 抬', '可增 register 到 L，减指令、更好藏延迟（换 ILP）', 'ok'],
  ];
  dirs.forEach(([t, d, g], i) => {
    const y = 238 + i * 52;
    body.push(gradCard(UID, g, 36, y, 648, 44, g === 'ok' ? '#a9bfa9' : '#cf9d92', 8));
    body.push(`<text class="dia-title" x="52" y="${y + 18}" font-size="10.5"${g === 'bad' ? ' fill="var(--seal-deep)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 36}" font-size="9">${d}</text>`);
  });

  body.push(sealCallout(36, 350, 648, 'K2（自然需求 96 regs）加 __launch_bounds__(256,4) 压到 64：超额 32 regs/thread 走 spill，换 4 blocks 驻留 —— 值不值由 §4 隐藏条件判', { size: 9.5 }));
  body.push(cap(36, 394, '全局 -maxrregcount 会压所有 kernel（含 register 宽裕的 compute-bound），per-kernel 用 __launch_bounds__ / __maxnreg__；最优值随架构变', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 408, body, { label: 'register 悬崖：CC 6.x 512 线程 64 regs 恰好占满 65536 得 2 blocks 50%，65 regs 需 66560 超容量掉到 1 block 25%；launch_bounds 给目标区间 L_reg=64，超则压 spill 增、低于且双参可抬换 ILP' }).svg();
}

/* ============================================================
 * 3.4 §4（afterHeading）— latency hiding：够用的 occupancy 反解
 * ============================================================ */
function hidingBudget() {
  const UID = 'g3q';
  const body = [];
  body.push(gradDefs(UID, [['mb', '#f7edde', '#f0e1c8'], ['cb', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '够用的 occupancy 从延迟隐藏条件反解 —— compute-bound 与 memory-bound 差一个量级', { size: 12, color: 'var(--ink-soft)' }));

  // 左：memory-bound O_min 随 ILP
  body.push(zone({ x: 36, y: 48, w: 316, h: 150, label: 'memory-bound：藏住 HBM 延迟需 52 warp load 在飞' }));
  body.push(cap(52, 84, 'O_min = L_SM/(s_warp·ILP·W_slots)（1.4 式 5）', { mono: true, size: 8.5 }));
  const mb = [['ILP 1', 0.81, '81%'], ['ILP 2', 0.41, '41%'], ['ILP 4', 0.20, '20%']];
  mb.forEach(([lab, v, pct], i) => {
    const y = 98 + i * 30;
    body.push(cap(110, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-warm sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="120" y="${y}" width="${v * 200}" height="14" rx="3"/>`);
    body.push(cap(120 + v * 200 + 8, y + 11, pct, { mono: true, size: 9, color: 'var(--ink-soft)' }));
  });

  // 右：compute-bound 命题 2
  body.push(zone({ x: 368, y: 48, w: 316, h: 150, label: 'compute-bound：喂满 FP32 管线（命题 2）' }));
  body.push(cap(384, 84, 'FMA 延迟 4 cycles × 4 scheduler = 16 条在飞', { size: 8.5 }));
  const cb = [['ILP 1 → 16 warps', 0.25, '25%'], ['ILP 4 → 4 warps', 0.0625, '6.25%']];
  cb.forEach(([lab, v, pct], i) => {
    const y = 98 + i * 30;
    body.push(cap(500, y + 11, lab, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-soft sig-bar" style="--i:${(0.3 + i * 0.15).toFixed(2)}" x="510" y="${y}" width="${v * 200}" height="14" rx="3"/>`);
    body.push(cap(510 + v * 200 + 8, y + 11, pct, { mono: true, size: 9, color: 'var(--ink-soft)' }));
  });
  body.push(cap(384, 176, '单发射宽度 1 warp FMA/cycle，Little\'s law 反解', { size: 8.5, color: 'var(--ink-faint)' }));

  // 下：反解资源预算 + K2 判定
  body.push(sunkCallout(36, 214, 648, '反解预算（式 5）：O_min → n_b_req = ⌈O_min·64/w_b⌉ → R_th_max = ⌊R_file/(n_b_req·threads_block)⌋', { size: 9.5, mono: true, weight: '650' }));
  body.push(cap(52, 256, 'memory-bound、ILP 1、256 线程：O_min 0.81 → 需 52 warps → 7 blocks（56 warps，O 0.875），预算 ⌊65536/1792⌋ = 36 regs', { size: 9.5 }));
  body.push(cap(52, 274, 'CC 7.0 粒度收紧：36 regs → 每 warp 1280，7×8×1280 = 71680 > 65536 装不下，须降到 32 regs（56×1024 = 57344 ≤ 65536）', { size: 9 }));

  body.push(gradCard(UID, 'seal', 36, 292, 648, 70, '#a83228'));
  body.push(cap(52, 314, 'K2（96 regs / 32 KB / 256 线程）：2 blocks、16 warps、O 0.25 —— register 绑定', { size: 10, weight: '650', color: 'var(--paper-raised)' }));
  body.push(cap(52, 334, 'ILP 1 时 16 < 52 藏不住 HBM，最小 ILP = ⌈52/16⌉ = 4；或 launch_bounds(256,4) 压到 64 regs → 32 warps，ILP 2 即藏住', { size: 9, color: 'var(--paper-raised)' }));
  body.push(cap(52, 352, '两条路：保 96 regs 提 ILP 到 4（与寄存器预算竞争），或压到 64 regs 换 occupancy（代价 spill）—— 实测对比定胜负', { size: 8.5, color: 'var(--paper-raised)' }));

  body.push(sealCallout(36, 378, 648, 'occupancy 越高越好是错误目标：目标是隐藏并发 W_active×ILP 达标，不是 occupancy 数值；先判 bound 类型再定目标', { size: 9.5 }));

  return scene(720, 418, body, { label: 'latency hiding 反解：memory-bound O_min 随 ILP 为 81%/41%/20%，compute-bound 喂满 FP32 需 16 warps 25% 或 ILP4 时 4 warps 6.25%；反解预算 O_min 到 block 数到 register 上限，K2 register 绑定 16 warps 藏不住需 ILP4 或压寄存器换 occupancy' }).svg();
}

/* ============================================================
 * 3.4 §5（afterHeading）— shared carveout 档位与容量悬崖
 * ============================================================ */
function carveoutCliff() {
  const UID = 'g3r';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, 'shared 容量悬崖：1 KB 预留与档位取整让 block 数在临界点掉一档', { size: 12, color: 'var(--ink-soft)' }));

  // 悬崖表（渐变行卡，理想项 vs 精确项）
  body.push(cap(36, 56, 'S_total = 233472 B（228 KB 最大档），S_alloc = S_sh + 1024（1 KB 预留）：', { size: 9.5, color: 'var(--ink-soft)' }));
  const rows = [
    ['32 KB', '7', '6', '1 KB 预留吃掉 1 block', true],
    ['48 KB', '4', '4', '静态上限档', false],
    ['64 KB', '3', '3', '须 opt-in', false],
    ['96 KB', '2', '2', '须 opt-in', false],
    ['112 KB', '2', '2', '233472/115712 = 2.018，贴着悬崖', true],
    ['116 KB', '1', '1', '跨悬崖：+4 KB 掉 1 block', true],
    ['227 KB', '1', '1', '每 block 上限，恰好占满', false],
  ];
  body.push(cap(110, 84, 'S_sh', { mono: true, size: 9, anchor: 'end', weight: '650' }));
  body.push(cap(180, 84, '理想项', { size: 9, anchor: 'middle', weight: '650' }));
  body.push(cap(250, 84, '精确项', { size: 9, anchor: 'middle', weight: '650' }));
  body.push(cap(320, 84, '备注', { size: 9, weight: '650' }));
  rows.forEach(([sh, ideal, exact, note, hot], i) => {
    const y = 94 + i * 28;
    body.push(gradCard(UID, hot ? 'warm' : 'cool', 36, y, 648, 24, hot ? '#cbb98d' : '#aebcd2', 6));
    body.push(`<text class="dia-title dia-mono" x="110" y="${y + 16}" text-anchor="end" font-size="9.5">${sh}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="180" y="${y + 16}" text-anchor="middle" font-size="9.5">${ideal}</text>`);
    body.push(`<text class="dia-mono" x="250" y="${y + 16}" text-anchor="middle" font-size="10"${hot ? ' fill="var(--seal-deep)" font-weight="650"' : ''}>${exact}</text>`);
    body.push(`<text class="dia-sub" x="320" y="${y + 16}" font-size="8.5"${hot ? ' fill="var(--seal-deep)"' : ''}>${note}</text>`);
  });

  // carveout 换档灵敏度
  body.push(cap(36, 312, 'carveout 换档（S_sh = 64 KB、S_alloc = 66560 B）：只有绑定约束的松紧才改变 occupancy', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(150, 341, '228 KB 档', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft sig-bar" style="--i:0" x="160" y="330" width="120" height="16" rx="3"/>`);
  body.push(cap(288, 341, '⌊233472/66560⌋ = 3 blocks', { mono: true, size: 9 }));
  body.push(cap(150, 367, '100 KB 档', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal sig-bar" style="--i:0.2" x="160" y="356" width="40" height="16" rx="3"/>`);
  body.push(cap(208, 367, '⌊102400/66560⌋ = 1 block', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(sealCallout(36, 388, 648, 'carveout 是 per-kernel hint（百分比取下一档更大容量，driver 可另选）；超 48 KB 动态 shared 须 opt-in，每 block 总量 ≤ 227 KB', { size: 9.5 }));
  body.push(cap(36, 432, 'K2 register 项 2 比 shared 项紧：换 100 KB 档后 shared 项 ⌊102400/33792⌋ = 3 仍宽于 2，occupancy 不变（非绑定约束）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 446, body, { label: 'shared 容量悬崖：S_total 233472 B、S_alloc 加 1 KB 预留，32 KB 理想 7 精确 6、112 KB 贴悬崖 2.018、116 KB 跨悬崖掉到 1；carveout 228 KB 档 3 blocks 对 100 KB 档 1 block，只有绑定约束松紧改变 occupancy' }).svg();
}

/* ============================================================
 * 3.4 §6（block 1）— NCU Utilization 三态堆叠条（K2 register 绑定）
 * ============================================================ */
function ncuUtilization() {
  const UID = 'g3j';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'NCU Utilization 三态 = 四约束取 min 的可视化：哪种资源分不出去的段最大，哪种就是绑定约束', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(52, 56, 'K2 kernel（256 threads/block、R_th = 96、S_sh = 32 KB）→ b_act = 2、W_active = 16、O = 0.25，register 绑定', { size: 10 }));

  // 四条资源堆叠条（总宽 440 px = 资源库存）
  const rows = [
    ['register', 49152 / 65536, 'unused', '49152/65536'],
    ['shared', 67584 / 233472, 'limiter', '67584/233472'],
    ['warp slot', 16 / 64, 'limiter', '16/64'],
    ['block slot', 2 / 32, 'limiter', '2/32'],
  ];
  rows.forEach(([lab, frac, rest, val], i) => {
    const y = 76 + i * 40;
    const aw = frac * 440;
    body.push(cap(170, y + 15, lab, { mono: true, size: 10, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-ink sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="180" y="${y}" width="${aw.toFixed(1)}" height="22" rx="3"/>`);
    body.push(`<rect class="dia-bar dia-bar-${rest === 'unused' ? 'warm' : 'soft'}" x="${(180 + aw + 2).toFixed(1)}" y="${y}" width="${(440 - aw - 2).toFixed(1)}" height="22" rx="3"/>`);
    body.push(cap(684, y + 15, val, { mono: true, size: 8.5, anchor: 'end' }));
  });
  body.push(`<rect class="dia-bar dia-bar-ink" x="180" y="252" width="14" height="10" rx="2"/>`);
  body.push(cap(200, 261, '已分给驻留 block（allocated）', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="360" y="252" width="14" height="10" rx="2"/>`);
  body.push(cap(380, 261, '被别的约束卡住分不出去（unallocated due to other limiter）', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="180" y="272" width="14" height="10" rx="2"/>`);
  body.push(cap(200, 281, '不足一个 block 最小需求的零头（unused，粒度取整的可视化）', { size: 9 }));

  body.push(sunkCallout(36, 296, 648, '读法：register 条满 + 零头、shared 条大段分不出去 → register 绑定；四约束 min(32, 8, ⌊65536/24576⌋=2, ⌊233472/33792⌋=6) = 2 blocks', { size: 9.5 }));
  body.push(cap(52, 338, 'Graphs 视图锯齿 = 粒度悬崖：每个台阶跳变对应 register/shared 悬崖；block 尺寸选平台区、避开悬崖右侧', { size: 9.5 }));
  body.push(cap(52, 356, '理论 occupancy（calculator/API 预测）≠ achieved（NCU 实测）：差距来自尾波量化、block 间负载不均、launch/退出瞬态', { size: 9.5 }));
  body.push(sealCallout(36, 368, 648, '旧 Excel spreadsheet 已废（NCU 逐字 replaces）—— 用 NCU Calculator 或运行时 API，两者同源；可存 .ncu-occ、Python 脚本化扫描', { size: 9.5 }));

  return scene(720, 408, body, { label: 'NCU Utilization 三态堆叠条：K2 kernel 的 register 条已满加零头，shared、warp slot、block slot 大段因 register 绑定分不出去，四约束取 min 得 2 blocks、occupancy 0.25' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/01-thread-hierarchy-simt',
    replacesBlock: 0,
    title: '四级层级：16777216 个线程的逻辑总量 → 270336 的物理驻留（62 波）',
    svg: threadHierarchy,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/01-thread-hierarchy-simt',
    replacesBlock: 1,
    title: '分支分歧：路径串行、被挡住的线程仍占槽 —— 等代价 k 路径 η = 1/k',
    svg: simtDivergence,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/01-thread-hierarchy-simt',
    replacesBlock: 2,
    title: 'block 调度与波次量化：62 满波 + 尾 64 blocks（6.1% 容量）',
    svg: blockScheduling,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/01-thread-hierarchy-simt',
    afterHeading: /^## 6\. /,
    title: 'cooperative groups：grid.sync 须共驻留，超容量循环等待死锁（命题 3）',
    svg: coopGridSync,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/02-memory-model-address-spaces',
    replacesBlock: 0,
    title: '六地址空间 → 四种物理位置：local 逻辑私有、物理在 HBM',
    svg: addressBacking,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/02-memory-model-address-spaces',
    afterHeading: /^## 2\. /,
    title: 'scope 五级 + fence 三级：fence 只管排序，可见性须配对（命题 1）',
    svg: fenceScope,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/02-memory-model-address-spaces',
    afterHeading: /^## 4\. /,
    title: '同步原语：__syncthreads 是 barrier + 可见性双语义，divergent 分支内即 hang',
    svg: syncPrimitives,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/02-memory-model-address-spaces',
    afterHeading: /^## 5\. /,
    title: 'atomic：保不丢更新、不保结果可复现 —— fp32 非结合与 histogram 两阶段',
    svg: atomicNondeterminism,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/02-memory-model-address-spaces',
    afterHeading: /^## 6\. /,
    title: 'unified memory：缺页三步迁移，1 GiB 带宽下界 16.777 ms（预取改谁在等）',
    svg: umMigration,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/03-stream-event-graph',
    replacesBlock: 0,
    title: 'stream → work queue（默认 8 条）：共享队列的假依赖',
    svg: streamQueue,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/03-stream-event-graph',
    afterHeading: /^## 3\. /,
    title: 'event：GPU 时间戳计时 + fork/join 跨 stream 依赖边',
    svg: eventDependency,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/03-stream-event-graph',
    replacesBlock: 1,
    title: 'copy-compute 三资源流水：3.206 ms → 2.236 ms（加速 1.434，上界 1.529）',
    svg: overlapTimeline,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/03-stream-event-graph',
    replacesBlock: 2,
    title: 'CUDA Graph 三阶段：t_inst 400 μs 摊到 n_rep —— 盈亏平衡 1000 次',
    svg: graphAmortize,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/04-occupancy-resource-constraints',
    replacesBlock: 0,
    title: 'occupancy 精确计算：粒度修正 → 四约束 min → API 权威值',
    svg: occupancyFlow,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/04-occupancy-resource-constraints',
    afterHeading: /^## 3\. /,
    title: 'register 悬崖：64 → 65 regs occupancy 腰斩；launch_bounds 给目标区间',
    svg: registerCliff,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/04-occupancy-resource-constraints',
    afterHeading: /^## 4\. /,
    title: 'latency hiding：够用的 occupancy 反解（compute-bound 6.25% 对 memory-bound 81%）',
    svg: hidingBudget,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/04-occupancy-resource-constraints',
    afterHeading: /^## 5\. /,
    title: 'shared carveout：1 KB 预留与容量悬崖（112 → 116 KB 掉 1 block）',
    svg: carveoutCliff,
  },
  {
    dim: 'gpu',
    slug: '03-cuda-programming-model/04-occupancy-resource-constraints',
    replacesBlock: 1,
    title: 'NCU Utilization 三态：分不出去的段最大者 = 绑定约束（K2）',
    svg: ncuUtilization,
  },
];