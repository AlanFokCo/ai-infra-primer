// gpu P8（08-nccl-collectives）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基 gpu-p02.mjs（渐变卡+软阴影+缓动脉冲+设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。
// 消息量约定：ring all-reduce 总量 2(n-1)/n·M vs 单阶段 (n-1)/n·M（勿混 2×）；总流量下界 2(n-1)M。
// census：8.1 block0 ring vs a2a 流量图；8.2 block0 两阶段环 / block1 归约树+广播树 / block2 逻辑→物理 / block3 流水时序；
//         8.3 block0 12-rank 双二叉树；8.4 block0 init 流程 / block1 GDR vs 非 GDR / block2 三协议 line / block3 dispatch 树
//         （8.4 两个 [c] 围栏不计；8.1 §7 API 表为 markdown 表不画）。
//         签名：8.1 §3 八原语消息量 / §5 regime 临界 / §6 放置映射；8.2 §6 星型对照 / §7 分层 ring；
//         8.3 §2 对数延迟 / §4 ring/tree 交叉 M* / §5 树形变体 / §6 算法选择；8.4 §4 transport 四件套 / §7 cost model / §8 NVLS。

import { scene, node, edge, zone, cap as kitCap, matrix, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（按 gpu-p02 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲：calcMode spline 缓动（端点慢中段快），渐变引用页面级固定 id
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" ` +
  `calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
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

// 矩形边界锚点：从 (cx,cy) 朝 (tx,ty) 方向 exits 矩形 w×h 的边界点
const anchor = (cx, cy, w, h, tx, ty) => {
  const dx = tx - cx, dy = ty - cy;
  const t = Math.min((w / 2) / Math.abs(dx || 1e-9), (h / 2) / Math.abs(dy || 1e-9));
  return [cx + dx * t, cy + dy * t];
};

// 渐变 defs + 软阴影（gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 设计化 callout：纸面下沉公式带 / 朱砂警示带（取代密集 monospace dump）
const sunkBand = (x, y, w, text, { size = 10.5, color, mono = true } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + 17, text, { mono, size, weight: '650', color });
const sealBand = (x, y, w, text, { size = 10, h = 26 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + 17, text, { size, color: 'var(--seal-deep)' });

// 渐变生长条（sig-bar：入场生长，reduced-motion 静态终态由 figure.css 兜底）
const sigBar = (x, y, w, h, fill, i, rx = 3) =>
  `<rect class="sig-bar" style="--i:${i.toFixed(2)}" x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="${fill}"/>`;

/* ============================================================
 * 8.1 §3（afterHeading）— 八原语消息量（均衡四 vs root 四）
 * ============================================================ */
function primitiveVolume() {
  const UID = 'g8a';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0'], ['warm', '#e8c9a8', '#d9b48c']]));

  body.push(cap(36, 24, '八个原语每 rank 各发多少字节（n=8，M=1 GB）：均衡四与 n 解耦，root 四有热点', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 648, h: 150, label: '均衡四原语：每 rank 发送与 n 解耦 · 无 root 热点 · 收发对称' }));
  const bal = [
    ['all-reduce', '2(n-1)/n·M', 1.75, '1.75 GB', 'seal'],
    ['all-gather', '(n-1)/n·M', 0.875, '0.875 GB', 'soft'],
    ['reduce-scatter', '(n-1)/n·M', 0.875, '0.875 GB', 'soft'],
    ['all-to-all', '(n-1)/n·M', 0.875, '0.875 GB · 每 peer M/n = 0.125', 'soft'],
  ];
  bal.forEach(([name, formula, v, lab, g], i) => {
    const y = 96 + i * 26;
    body.push(cap(52, y, name, { mono: true, size: 10.5 }));
    body.push(cap(170, y, formula, { mono: true, size: 9 }));
    body.push(sigBar(350, y - 12, v * 160, 16, `url(#${UID}-${g})`, i * 0.15));
    body.push(cap(350 + v * 160 + 8, y, lab, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(zone({ x: 36, y: 214, w: 648, h: 150, label: 'root 四原语：root 链路是潜在热点 —— 负载有界 vs 依赖实现' }));
  const root = [
    ['broadcast', 'root ≥ M · chain 每转发者 M', 1.0, 'root 1 GB · tree 分摊 → 8.3', 'warm'],
    ['reduce', '非 root M · star root 收 (n-1)M', 1.0, '非 root 1 GB · root 收 7 GB', 'warm'],
    ['gather', '非 root M/n · root 收 (n-1)/n·M', 0.125, '0.125 GB · root 收 0.875（有界）', 'soft'],
    ['scatter', 'root (n-1)/n·M · 各收 M/n', 0.875, 'root 发 0.875 GB（有界）', 'soft'],
  ];
  root.forEach(([name, formula, v, lab, g], i) => {
    const y = 262 + i * 26;
    body.push(cap(52, y, name, { mono: true, size: 10.5 }));
    body.push(cap(170, y, formula, { size: 9 }));
    body.push(sigBar(350, y - 12, v * 160, 16, `url(#${UID}-${g})`, 0.6 + i * 0.15));
    body.push(cap(350 + v * 160 + 8, y, lab, { mono: true, size: 9.5 }));
  });

  body.push(cap(36, 386, '命题 1（a2a）：M 切 n 份每份 M/n、第 j 份发 rank j —— 每 rank (n-1)·M/n、每 peer M/n，自环份留本地不发', { size: 10 }));
  body.push(sealBand(36, 392, 648, '坑：每 rank 与每 peer 差 (n-1) 倍；含自环多计 M/n = 125 MB；ncclAlltoAll 的 count = 每 peer 元素数'));
  body.push(cap(36, 432, 'AR = RS + AG：(n-1)/n + (n-1)/n = 2(n-1)/n —— ZeRO 梯度 RS + 参数 AG 与 DP 同构，通信量一点没涨', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 440, body, { label: '八原语每 rank 发送量：均衡四 all-reduce 1.75 GB 其余 0.875 GB 与 n 解耦，root 四 broadcast reduce 依赖实现 gather scatter 有界，a2a 每 peer 0.125 GB 自环不发' }).svg();
}

/* ============================================================
 * 8.1 §4（block 0）— ring vs all-to-all 流量模式（n=4）
 * ============================================================ */
function ringVsA2a() {
  const UID = 'g8b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '流量模式对比（n=4）：ring 只与 2 个邻居通信、负载持续均匀；all-to-all 完全图、单跳直达', { size: 12, color: 'var(--ink-soft)' }));

  // 左：ring 方形环
  body.push(zone({ x: 36, y: 48, w: 300, h: 220, label: 'ring all-reduce（n=4）' }));
  const r = [
    node({ id: 'r0', x: 76, y: 88, w: 64, h: 36, role: 'data', title: 'r0', mono: true, titleSize: 11 }),
    node({ id: 'r1', x: 232, y: 88, w: 64, h: 36, role: 'data', title: 'r1', mono: true, titleSize: 11 }),
    node({ id: 'r2', x: 232, y: 196, w: 64, h: 36, role: 'data', title: 'r2', mono: true, titleSize: 11 }),
    node({ id: 'r3', x: 76, y: 196, w: 64, h: 36, role: 'data', title: 'r3', mono: true, titleSize: 11 }),
  ];
  nodes.push(...r); body.push(...r.map((n) => n.svg));
  body.push(edge(r[0], r[1], { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'e0', arrow: false }));
  body.push(arrowHead(r[1].left[0], r[1].left[1], 1, 0));
  body.push(edge(r[1], r[2], { nodes, portFrom: r[1].bottom, portTo: r[2].top, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'e1', arrow: false }));
  body.push(arrowHead(r[2].top[0], r[2].top[1], 0, 1));
  body.push(`<path class="dia-edge" d="M 232 214 H 140"/>`);
  body.push(pathPulse('M 232 214 H 140', { dur: 1.2, delay: 0.8 }));
  body.push(arrowHead(140, 214, -1, 0));
  body.push(`<path class="dia-edge" d="M 108 196 V 124"/>`);
  body.push(pathPulse('M 108 196 V 124', { dur: 1.2, delay: 1.2 }));
  body.push(arrowHead(108, 124, 0, -1));
  body.push(cap(186, 284, '共 2(n-1) = 6 步转发', { size: 9.5, anchor: 'middle' }));
  body.push(cap(186, 298, '邻居链路一直均匀满载', { size: 9.5, anchor: 'middle' }));

  // 右：a2a 完全图 K4
  body.push(zone({ x: 384, y: 48, w: 300, h: 220, label: 'all-to-all（完全图）' }));
  const q = [
    node({ id: 'q0', x: 424, y: 88, w: 64, h: 36, role: 'attn', title: 'r0', mono: true, titleSize: 11 }),
    node({ id: 'q1', x: 580, y: 88, w: 64, h: 36, role: 'attn', title: 'r1', mono: true, titleSize: 11 }),
    node({ id: 'q2', x: 580, y: 196, w: 64, h: 36, role: 'attn', title: 'r2', mono: true, titleSize: 11 }),
    node({ id: 'q3', x: 424, y: 196, w: 64, h: 36, role: 'attn', title: 'r3', mono: true, titleSize: 11 }),
  ];
  nodes.push(...q); body.push(...q.map((n) => n.svg));
  const sides = [
    ['M 488 106 H 580', 580, 106, 1, 0, 0.2],
    ['M 612 124 V 196', 612, 196, 0, 1, 0.6],
    ['M 580 214 H 488', 488, 214, -1, 0, 1.0],
    ['M 456 196 V 124', 456, 124, 0, -1, null],
  ];
  sides.forEach(([d, ax, ay, dx, dy, dl]) => {
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (dl !== null) body.push(pathPulse(d, { dur: 1.2, delay: dl }));
    body.push(arrowHead(ax, ay, dx, dy));
  });
  body.push(`<path class="dia-edge dash" d="M 482 124 L 586 196"/>`);
  body.push(pathPulse('M 482 124 L 586 196', { dur: 1.4, delay: 1.4 }));
  body.push(arrowHead(586, 196, 104, 72));
  body.push(`<path class="dia-edge dash" d="M 586 124 L 482 196"/>`);
  body.push(arrowHead(482, 196, -104, 72));
  body.push(cap(534, 284, '单跳直达 · 每 peer M/n = 0.125 GB', { size: 9.5, anchor: 'middle' }));
  body.push(cap(534, 298, '要全对分带宽 + 突发；热 expert 偏斜造成多对一涌入（10.3）', { size: 9, anchor: 'middle' }));

  body.push(sunkBand(36, 310, 648, '语义差一条：all-reduce 有归约（数据被求和改变）；a2a 纯数据搬运 —— EP combine 加权求和在接收后本地做', { size: 10, mono: false }));
  body.push(cap(36, 350, '均衡 a2a 是均匀流量：每 rank 收发 (n-1)/n·M，给所有 peer 各发一份、收一份；NVSwitch 非阻塞，任意收发对都满带宽，域内总注入不变', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: 'n=4 流量模式对比：ring 四节点方形环六步转发邻居链路均匀负载，all-to-all 完全图单跳直达每 peer M/n 全对分带宽需求与偏斜 incast' }).svg();
}

/* ============================================================
 * 8.1 §5（afterHeading）— regime 临界 M_c：两项相等 + 两负载各落一侧
 * ============================================================ */
function regimeBalance() {
  const UID = 'g8n';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df'], ['chip', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, '延迟主导还是带宽主导：令式 (2) 两项相等，解出临界 M_c = nα/β（n=8 → 5.93 MB）', { size: 12, color: 'var(--ink-soft)' }));

  // 两项卡：左名/右值双栏
  body.push(gradCard(UID, 'warm', 36, 48, 300, 72, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="52" y="72" font-size="12.5">延迟项 2(n-1)α</text>`);
  body.push(`<text class="dia-sub" x="52" y="92" font-size="8.5">与 M 无关 · 随 n 线性涨 · 填充/排空固定成本（α=2 μs 教学假设）</text>`);
  body.push(`<text class="dia-mono" x="320" y="72" text-anchor="end" font-size="12" fill="var(--ink-soft)" font-weight="650">0.028 ms</text>`);
  body.push(gradCard(UID, 'cool', 384, 48, 300, 72, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="400" y="72" font-size="12.5">带宽项 2(n-1)/n·Mβ</text>`);
  body.push(`<text class="dia-sub" x="400" y="92" font-size="8.5">随 M 线性 · 与 n 基本无关（M=1 GB，β=1/370.8 GB/s）</text>`);
  body.push(`<text class="dia-mono" x="668" y="72" text-anchor="end" font-size="12" fill="var(--seal-deep)" font-weight="650">4.72 ms</text>`);
  body.push(cap(360, 138, 'M = M_c 时两项相等', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 位置示意轴（非对数比例，坐标不动）：两个真实负载各落一侧
  body.push(cap(36, 152, '两个真实负载各落一侧（横轴位置仅示意，非对数比例）：带宽项/延迟项 = M/M_c', { size: 10 }));
  body.push(`<line class="dia-edge strong" x1="60" y1="200" x2="660" y2="200"/>`);
  body.push(arrowHead(660, 200, 1, 0));
  const marks = [
    [140, 'serving decode 0.61 MB', '0.104× M_c · 延迟主导', 'var(--seal)', true],
    [480, 'DDP 桶 25 MiB', '大于 M_c · 带宽主导', '#cbb98d', false],
    [620, '训练梯度 ≈13.96 GB', '≈2353× M_c · 带宽主导', '#9fb0c6', false],
  ];
  marks.forEach(([x, top, bottom, c, hot]) => {
    body.push(`<line class="dia-edge dash" x1="${x}" y1="186" x2="${x}" y2="214"/>`);
    body.push(`<circle cx="${x}" cy="200" r="5" fill="${c}"/>`);
    body.push(cap(x, 178, top, { mono: true, size: 9, anchor: 'middle' }));
    body.push(cap(x, 228, bottom, { size: 9, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(gradCard(UID, 'seal', 330, 188, 60, 24, '#a83228', 6));
  body.push(cap(360, 204, 'M_c', { mono: true, size: 11, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(360, 178, '两项相等', { size: 9, anchor: 'middle' }));
  body.push(cap(360, 228, '5.93 MB', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  // 优化方向两卡
  body.push(gradCard(UID, 'cool', 36, 252, 316, 64, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="276" font-size="12">大消息：抓有效带宽</text>`);
  body.push(`<text class="dia-sub" x="52" y="296" font-size="9">ring 带宽最优（8.2）· NVLS 每 rank 发送降到 M（7.1 §6）</text>`);
  body.push(gradCard(UID, 'chip', 368, 252, 316, 64, '#cf9d92'));
  body.push(`<text class="dia-title" x="384" y="276" font-size="12">小消息：压跳数</text>`);
  body.push(`<text class="dia-sub" x="384" y="296" font-size="9">tree O(log n)（8.3）· NVLS 约 2 跳 · custom kernel（inference 8.1 §2）</text>`);

  body.push(cap(36, 340, 'M = 1 GB 时比值 M/M_c ≈ 168.6 —— 与 §2 实例 4.72 ms vs 0.028 ms 一致；小消息像寄信（固定手续占大头），大消息像搬货（按重量计费）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealBand(36, 352, 648, '注意：M_c 是 ring 内部延迟项与带宽项的临界，不是 ring/tree 算法切换点', { h: 40 }));
  body.push(cap(48, 385, '算法间交叉来自实测带宽差（8.3 M* ≈ 1.83 MB）；理想 α-β 模型两者带宽项相同、无交叉 —— 两个临界勿混', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 414, 'a2a 另算：T ≈ α_a2a + (n-1)/n·Mβ，单跳直达延迟项小；M=1 GB 带宽项 ≈2.36 ms；逐 peer 消息小（M/n）则每条消息固定开销占比高', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 426, body, { label: 'regime 临界：延迟项 0.028 ms 与带宽项 4.72 ms 在 M_c 5.93 MB 处相等；serving decode 0.61 MB 落延迟侧、DDP 桶 25 MiB 与训练梯度 13.96 GB 落带宽侧；大消息抓带宽小消息压跳数' }).svg();
}

/* ============================================================
 * 8.1 §6（afterHeading）— 原语是语义、链路是放置
 * ============================================================ */
function placementMap() {
  const UID = 'g8o';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, '原语是语义，链路是放置：rank 摆在哪些 GPU 上，决定走哪条物理路径', { size: 12, color: 'var(--ink-soft)' }));

  const a = node({ id: 'a', x: 36, y: 48, w: 180, h: 52, role: 'data', title: '同一个 ncclAllReduce', sub: '原语语义不变', titleSize: 11, subSize: 8.5 });
  const b = node({ id: 'b', x: 270, y: 48, w: 180, h: 52, role: 'op', title: 'communicator 放置', sub: 'rank ↔ GPU 映射', titleSize: 11, subSize: 8.5 });
  const c = node({ id: 'c', x: 504, y: 48, w: 180, h: 52, role: 'proj', title: 'transport 随放置变', sub: 'p2p / shm / net / collNet', titleSize: 11, subSize: 8.5 });
  nodes.push(a, b, c); body.push(a.svg, b.svg, c.svg);
  body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'p', arrow: false }));
  body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  body.push(edge(b, c, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'q', arrow: false }));
  body.push(arrowHead(c.left[0], c.left[1], 1, 0));

  // 四行放置卡：左范围/路径、右 transport/带宽 双栏
  const rows = [
    ['warm', '#cbb98d', 'NVLink 域内', 'GPU → NVSwitch → GPU（PATH_NVL）', 'p2p · 370.8 GB/s', '模型单向（7.2 式 (2)），peer 映射直访（7.3）'],
    ['mid', '#c6c0af', '同机 PCIe（无 NVLink）', '同 root complex / PCIe switch（PATH_PHB 等）', 'p2p 或 shm · ≤64 GB/s', 'P2P 不可行（ACS/IOMMU）时 host 共享内存中转，再扣折扣'],
    ['cool', '#aebcd2', '跨节点', 'NIC → fabric → NIC', 'net · 50 GB/s', 'IB RDMA / socket，400G NIC 线速；GDR 直路见 9.2'],
    ['ok', '#a9bfa9', '网内归约', 'NVSwitch SHARP / IB SHARP', 'NVLS 独立 / collNet', '归约搬进交换芯片（7.1 §6 / 10.2），不在 transport 表'],
  ];
  rows.forEach(([g, stroke, name, path, tr, sub], i) => {
    const y = 124 + i * 56;
    body.push(gradCard(UID, g, 36, y, 648, 48, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 20}" font-size="12.5">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="52" y="${y + 38}" font-size="8.5">${path}</text>`);
    body.push(`<text class="dia-mono" x="668" y="${y + 20}" text-anchor="end" font-size="11" fill="var(--ink-soft)" font-weight="650">${tr}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 38}" text-anchor="end" font-size="8.5">${sub}</text>`);
  });

  // 9× 带宽差
  body.push(cap(36, 366, '放置的算术依据：节点内 vs 机间的数量级差（回顾 7.2 §7）', { size: 10 }));
  body.push(cap(140, 387, 'NVLink 450', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(150, 376, 405, 14, `url(#${UID}-cool)`, 0));
  body.push(cap(563, 387, 'GB/s 单向', { mono: true, size: 9 }));
  body.push(cap(140, 409, 'NIC 50', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(sigBar(150, 398, 45, 14, `url(#${UID}-seal)`, 0.2));
  body.push(cap(203, 409, '= 9×（B200：900/50 = 18×）—— 高频集合留域内，跨机按 rail 与分层 ring 组织（10.2）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 424, body, { label: '原语是语义链路是放置：同一 ncclAllReduce 经 communicator 放置决定 transport；NVLink 域内 p2p 370.8、同机 PCIe p2p 或 shm 64、跨机 net 50、网内归约 NVLS collNet；NVLink 对 NIC 9 倍带宽差' }).svg();
}

/* ============================================================
 * 8.2 §2（block 0）— ring 两阶段：scatter-reduce + all-gather
 * ============================================================ */
function ringTwoPhase() {
  const UID = 'g8c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#e8c9a8', '#d9b48c'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'ring all-reduce 两阶段：scatter-reduce + all-gather 各 n-1 步、每步每 rank 发 M/n —— 合计 2(n-1)/n·M', { size: 12, color: 'var(--ink-soft)' }));

  // 左：逻辑环 n=4
  body.push(zone({ x: 36, y: 48, w: 240, h: 200, label: '逻辑环（n=4）' }));
  const r = [
    node({ id: 'r0', x: 60, y: 80, w: 56, h: 32, role: 'data', title: 'r0', mono: true, titleSize: 10.5 }),
    node({ id: 'r1', x: 196, y: 80, w: 56, h: 32, role: 'data', title: 'r1', mono: true, titleSize: 10.5 }),
    node({ id: 'r2', x: 196, y: 180, w: 56, h: 32, role: 'data', title: 'r2', mono: true, titleSize: 10.5 }),
    node({ id: 'r3', x: 60, y: 180, w: 56, h: 32, role: 'data', title: 'r3', mono: true, titleSize: 10.5 }),
  ];
  nodes.push(...r); body.push(...r.map((n) => n.svg));
  body.push(edge(r[0], r[1], { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'e0', arrow: false }));
  body.push(arrowHead(r[1].left[0], r[1].left[1], 1, 0));
  body.push(edge(r[1], r[2], { nodes, portFrom: r[1].bottom, portTo: r[2].top, pulse: true, dur: 1.2, delay: 0.35, uid: UID, eid: 'e1', arrow: false }));
  body.push(arrowHead(r[2].top[0], r[2].top[1], 0, 1));
  body.push(`<path class="dia-edge" d="M 196 196 H 116"/>`);
  body.push(pathPulse('M 196 196 H 116', { dur: 1.2, delay: 0.7 }));
  body.push(arrowHead(116, 196, -1, 0));
  body.push(`<path class="dia-edge" d="M 88 180 V 112"/>`);
  body.push(pathPulse('M 88 180 V 112', { dur: 1.2, delay: 1.05 }));
  body.push(arrowHead(88, 112, 0, -1));
  body.push(cap(156, 236, '每步每 rank 发 M/n', { size: 9, anchor: 'middle' }));

  // 右上：6 步时间轴
  body.push(cap(310, 60, '2(n-1) = 6 步（n=4 示意）', { mono: true, size: 10 }));
  body.push(sigBar(310, 81, 186, 10, `url(#${UID}-warm)`, 0, 5));
  body.push(sigBar(496, 81, 186, 10, `url(#${UID}-seal)`, 0.3, 5));
  body.push(cap(403, 74, 'scatter-reduce（3 步）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(589, 74, 'all-gather（3 步）', { size: 9.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="310" y1="90" x2="682" y2="90"/>`);
  for (let s = 1; s <= 6; s++) {
    const x = 310 + (s - 0.5) * 62;
    body.push(`<line class="dia-edge" x1="${x}" y1="85" x2="${x}" y2="95"/>`);
    body.push(cap(x, 108, String(s), { mono: true, size: 9, anchor: 'middle' }));
  }
  body.push(cap(310, 130, 'scatter-reduce：部分和按环累加，结束时每 rank 恰持一个全和块', { size: 9.5 }));
  body.push(cap(310, 146, 'all-gather：各 rank 把自己的全和块按环转发，结束时集齐 n 个全和块', { size: 9.5 }));

  // 右下：两阶段终态矩阵（行 = rank，列 = chunk）
  body.push(matrix({ x: 330, y: 190, n: 4, cell: 18, gap: 3, on: () => true, hot: (i, j) => i === j, warm: (i, j) => i !== j, label: 'SR 终态' }));
  body.push(matrix({ x: 540, y: 190, n: 4, cell: 18, gap: 3, on: () => true, hot: () => true, label: 'AG 终态' }));
  for (let i = 0; i < 4; i++) {
    body.push(cap(322, 190 + i * 21 + 13, `r${i}`, { mono: true, size: 8, anchor: 'end' }));
    body.push(cap(532, 190 + i * 21 + 13, `r${i}`, { mono: true, size: 8, anchor: 'end' }));
    body.push(cap(330 + i * 21 + 9, 283, `c${i}`, { mono: true, size: 8, anchor: 'middle' }));
    body.push(cap(540 + i * 21 + 9, 283, `c${i}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(330, 302, '朱砂 = 已算好的全和块 · 赭色 = 部分和', { size: 8.5 }));
  body.push(cap(540, 302, '集齐 n 个全和块 = 完整归约向量', { size: 8.5 }));

  body.push(sunkBand(36, 318, 648, '每 rank 发送 = (n-1)·M/n + (n-1)·M/n = 2(n-1)/n·M（式 1）；n=8, M=1 GB → 1.75 GB（接收同量）', { size: 10 }));
  body.push(cap(36, 358, '单阶段（RS 或 AG）每 rank (n-1)/n·M = 0.875 GB —— all-reduce 总量是它的 2 倍，勿混（§3）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 376, '归纳不变式在 training 4.1 §2.2 已证：第 s 步每块部分和累加 s+1 份贡献，这里直接取结论', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: 'ring 两阶段：逻辑环每步发 M/n，六步时间轴前三步 scatter-reduce 终态每 rank 持一个全和块对角，后三步 all-gather 终态集齐全部全和块，每 rank 合计 2(n-1)/n·M' }).svg();
}

/* ============================================================
 * 8.2 §3（block 1）— 下界证明：归约树 + 广播树两类不相交
 * ============================================================ */
function lowerBoundTrees() {
  const UID = 'g8d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '下界证明骨架：切 chunk → 按信息状态分类传输 → 证不相交 → 计数相加 —— 总流量 ≥ 2(n-1)M', { size: 12, color: 'var(--ink-soft)' }));

  // 归约树（部分和流入 r_c）
  body.push(zone({ x: 36, y: 48, w: 310, h: 170, label: '归约树：运的是还没算完的部分和' }));
  const ra = node({ id: 'ra', x: 60, y: 84, w: 64, h: 32, role: 'data', title: 'r_a', mono: true, titleSize: 10.5 });
  const rb = node({ id: 'rb', x: 60, y: 148, w: 64, h: 32, role: 'data', title: 'r_b', mono: true, titleSize: 10.5 });
  const md = node({ id: 'md', x: 170, y: 116, w: 64, h: 32, role: 'op', title: '…', mono: true, titleSize: 10.5 });
  const rc = node({ id: 'rc', x: 262, y: 116, w: 64, h: 32, role: 'attn', title: 'r_c', mono: true, titleSize: 10.5 });
  nodes.push(ra, rb, md, rc); body.push(ra.svg, rb.svg, md.svg, rc.svg);
  [[ra, md, 0], [rb, md, 0.3], [md, rc, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `u${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(294, 164, '首个持齐全和', { size: 8, anchor: 'middle' }));
  body.push(cap(190, 200, 'n-1 个贡献各首次离开源 rank 一次', { size: 9, anchor: 'middle' }));
  body.push(cap(190, 214, '源互异 · 每次 ≥ M/n → 流量 ≥ (n-1)·M/n', { size: 9, anchor: 'middle' }));

  // 广播树（全和流出 r_c）
  body.push(zone({ x: 374, y: 48, w: 310, h: 170, label: '广播树：运的是已经算好的全和' }));
  const rc2 = node({ id: 'rc2', x: 398, y: 116, w: 64, h: 32, role: 'attn', title: 'r_c', mono: true, titleSize: 10.5 });
  const md2 = node({ id: 'md2', x: 496, y: 116, w: 64, h: 32, role: 'op', title: '…', mono: true, titleSize: 10.5 });
  const ra2 = node({ id: 'ra2', x: 596, y: 84, w: 64, h: 32, role: 'data', title: 'r_a', mono: true, titleSize: 10.5 });
  const rb2 = node({ id: 'rb2', x: 596, y: 148, w: 64, h: 32, role: 'data', title: 'r_b', mono: true, titleSize: 10.5 });
  nodes.push(rc2, md2, ra2, rb2); body.push(rc2.svg, md2.svg, ra2.svg, rb2.svg);
  [[rc2, md2, 0.9], [md2, ra2, 1.2], [md2, rb2, 1.5]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `d${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(530, 200, 'n-1 个 rank 各须流入 ≥ M/n 全和', { size: 9, anchor: 'middle' }));
  body.push(cap(530, 214, '广播树流量 ≥ (n-1)·M/n', { size: 9, anchor: 'middle' }));

  // 不相交相加链
  body.push(cap(360, 236, '两类传输不相交（一次传输要么携带部分和、要么携带全和）→ 字节直接相加', { size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  const t1 = node({ id: 't1', x: 36, y: 252, w: 130, h: 48, role: 'proj', title: '(n-1)·M/n', sub: '归约树界', mono: true, titleSize: 12, subSize: 8.5 });
  const t2 = node({ id: 't2', x: 196, y: 252, w: 130, h: 48, role: 'proj', title: '(n-1)·M/n', sub: '广播树界', mono: true, titleSize: 12, subSize: 8.5 });
  const t3 = node({ id: 't3', x: 356, y: 252, w: 150, h: 48, role: 'attn', title: '2(n-1)·M/n', sub: '每 chunk 下界', mono: true, titleSize: 12, subSize: 8.5 });
  const t4 = node({ id: 't4', x: 536, y: 252, w: 148, h: 48, role: 'attn', title: '2(n-1)M', sub: '总流量下界（式 3）', mono: true, titleSize: 13, subSize: 8.5 });
  nodes.push(t1, t2, t3, t4); body.push(t1.svg, t2.svg, t3.svg, t4.svg);
  body.push(cap(181, 266, '+', { size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(341, 266, '=', { size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(521, 266, '×n', { size: 12, anchor: 'middle', color: 'var(--ink-faint)' }));
  [[t1, t2, 1.6], [t2, t3, 1.9], [t3, t4, 2.2]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: dl, uid: UID, eid: `s${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(521, 312, 'n chunk 求和', { size: 8, anchor: 'middle' }));

  body.push(cap(36, 332, '推论（负载均衡）：max_r S_r ≥ (1/n)·Σ S_r ≥ 2(n-1)/n·M —— ring 每步每 rank 同量、天然负载均衡，达到下界 → 带宽最优', { size: 9.5 }));
  body.push(sunkBand(36, 340, 648, 'n=8, M=1 GB：总流量下界 14 GB · 每 rank 下界 1.75 GB = ring 实发 1.75 GB（达到下界）', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 382, '单阶段界分开看：归约树界 = RS 总下界 (n-1)M、广播树界 = AG 总下界 —— 每 rank (n-1)/n·M 是总量之半', { size: 9.5 }));
  body.push(sealBand(36, 390, 648, '坑：把单阶段 0.875 GB 当 all-reduce 总下界会少算一半 —— 「ring 达到下界」变「ring 超界 2×」假象'));
  body.push(cap(36, 434, '弱界 S_r ≥ M 只数「自有份离开」、漏中继转发（约再一个 M）—— 差 1.75× 不足闭合；必须切 chunk 分类传输', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 444, body, { label: '下界证明：归约树 n-1 个贡献各离开源一次加广播树 n-1 个 rank 各流入全和，两类不相交相加每 chunk 2(n-1)M/n，乘 n 得总流量 2(n-1)M，负载均衡每 rank 2(n-1)/n·M ring 达到下界' }).svg();
}

/* ============================================================
 * 8.2 §4（block 2）— 逻辑环落到物理拓扑（八边环 + switch 路径）
 * ============================================================ */
function ringPhysical() {
  const UID = 'g8e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['op', '#f0f0f4', '#e2e2ea']]));

  body.push(cap(36, 24, '逻辑环落到物理拓扑：环邻居关系是逻辑的 —— HGX 每跳实际走 GPU→NVSwitch→GPU', { size: 12, color: 'var(--ink-soft)' }));

  // 左：8 rank 逻辑环（八边形）
  body.push(zone({ x: 36, y: 48, w: 330, h: 240, label: '逻辑环（NCCL 搜索得到）' }));
  const cx = 201, cy = 175, R = 88;
  const centers = [];
  for (let k = 0; k < 8; k++) {
    const a = (-90 + k * 45) * Math.PI / 180;
    centers.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  centers.forEach(([px, py], k) => {
    const n = node({ id: `n${k}`, x: px - 20, y: py - 13, w: 40, h: 26, role: k === 0 ? 'attn' : 'data', title: String(k), mono: true, titleSize: 11 });
    nodes.push(n); body.push(n.svg);
  });
  for (let k = 0; k < 8; k++) {
    const [ax, ay] = centers[k], [bx, by] = centers[(k + 1) % 8];
    const p = anchor(ax, ay, 40, 26, bx, by);
    const q = anchor(bx, by, 40, 26, ax, ay);
    const d = `M ${p[0].toFixed(1)} ${p[1].toFixed(1)} L ${q[0].toFixed(1)} ${q[1].toFixed(1)}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.6, delay: k * 0.2 }));
    body.push(arrowHead(q[0], q[1], bx - ax, by - ay));
  }
  body.push(cap(201, 302, '每 rank 只与 prev/next 通信 · 环排列任意（非阻塞）', { size: 9.5, anchor: 'middle' }));

  // 右：物理 switch 路径（渐变卡）
  body.push(zone({ x: 390, y: 48, w: 294, h: 130, label: '物理路径（HGX H100）' }));
  const card = (g, x, y, w, h, stroke, title, sub, tsize) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 4 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub dia-mono" x="${x + w / 2}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="8">${sub}</text>`);
  };
  card('warm', 406, 88, 80, 52, '#cbb98d', 'GPU_i', 'rank i', 11);
  card('op', 506, 88, 86, 52, '#b6b6c4', 'NVSwitch', 'crossbar', 10.5);
  card('warm', 608, 88, 60, 52, '#cbb98d', 'GPU_i+1', null, 9.5);
  body.push(`<path class="dia-edge" d="M 486 114 H 506"/>`);
  body.push(pathPulse('M 486 114 H 506', { dur: 1.1, delay: 0.3 }));
  body.push(arrowHead(506, 114, 1, 0));
  body.push(`<path class="dia-edge" d="M 592 114 H 608"/>`);
  body.push(pathPulse('M 592 114 H 608', { dur: 1.1, delay: 0.8 }));
  body.push(arrowHead(608, 114, 1, 0));
  body.push(cap(537, 158, '每跳单向：raw 450 / 模型 370.8 GB/s', { size: 9, anchor: 'middle' }));
  body.push(cap(537, 196, '环排列任意：非阻塞保证任意环排列都满带宽接通', { size: 9.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 366 168 C 378 168, 378 114, 390 114"/>`);

  body.push(sunkBand(36, 310, 648, 'ncclBuildRings（rings.cc L29）：按 next 指针走 n 步生成环 + 两道校验 —— 回到起点（L51）+ 全 rank 恰覆盖一次', { size: 9.5, mono: false }));
  body.push(cap(36, 350, '直连拓扑边界：环边须落真实直连链路、每对带宽均分 —— 下界是拓扑无关的流量计算，达到下界所需带宽由拓扑供给', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 360, body, { label: '八 rank 逻辑环每条边映射为 GPU 经 NVSwitch crossbar 到下一 GPU 的物理路径，每跳有效 370.8 GB/s，ncclBuildRings 两道校验保证单循环全覆盖' }).svg();
}

/* ============================================================
 * 8.2 §5（block 3）— chunking 流水时序 + 多 ring 带宽聚合
 * ============================================================ */
function ringPipeline() {
  const UID = 'g8f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['soft', '#c9c4b8', '#b3ada0'], ['warm', '#e8c9a8', '#d9b48c'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'chunking/pipelining：不减少字节数，但让 n 条邻居链路同时忙 —— 保证下界带宽可达', { size: 12, color: 'var(--ink-soft)' }));

  // 步 × rank 网格（scatter-reduce，n=4）
  for (let s = 1; s <= 3; s++) body.push(cap(135 + (s - 1) * 180 + 75, 60, `步 ${s}`, { mono: true, size: 10, anchor: 'middle' }));
  const sends = [[0, 3, 2], [1, 0, 3], [2, 1, 0], [3, 2, 1]];
  sends.forEach((row, i) => {
    const y = 70 + i * 44;
    body.push(cap(120, y + 20, `r${i}`, { mono: true, size: 10, anchor: 'end' }));
    row.forEach((c, s) => {
      const n = node({ id: `c${i}${s}`, x: 135 + s * 180, y, w: 150, h: 30, role: 'data', title: `发 c${c}`, mono: true, titleSize: 10.5 });
      nodes.push(n); body.push(n.svg);
    });
    const d = `M 135 ${y + 36} H 645`;
    body.push(`<line class="dia-edge" x1="135" y1="${y + 36}" x2="645" y2="${y + 36}"/>`);
    body.push(pathPulse(d, { dur: 1.8, delay: i * 0.3 }));
  });
  body.push(`<line class="dia-edge" x1="135" y1="252" x2="285" y2="252"/>`);
  body.push(`<line class="dia-edge" x1="315" y1="252" x2="645" y2="252"/>`);
  body.push(cap(210, 266, '填充期', { size: 9, anchor: 'middle' }));
  body.push(cap(480, 266, '稳态：n 条邻居链路同时满载', { size: 9, anchor: 'middle' }));

  body.push(sunkBand(36, 276, 648, '延迟项 = 流水线填充/排空 2(n-1)α（与 M 无关、不随 chunk 数叠加）；带宽项 = 稳态传输 2(n-1)/n·Mβ', { size: 9.5, mono: false }));
  body.push(cap(36, 318, '每字节延迟摊薄 2(n-1)α/M → 0：n=8, M=1 GB → 2.8e-14 s/B ≈ β 的 1/96 —— 大消息稳稳落在带宽主导一侧', { size: 9.5 }));

  // 多 ring 带宽聚合
  body.push(cap(36, 340, '多 ring 并行（k channel 各搬 M/k）：带宽项 ÷ k、延迟项不变（式 6）', { size: 10.5 }));
  const ks = [['k=1', 4.72, 'soft', '4.72 ms'], ['k=4', 1.18, 'warm', '1.18 ms'], ['k=8', 0.59, 'seal', '0.59 ms（延迟项恒 0.028 ms）']];
  ks.forEach(([lab, t, g, val], i) => {
    const y = 350 + i * 22;
    body.push(cap(110, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(sigBar(120, y, t * 80, 14, `url(#${UID}-${g})`, i * 0.2));
    body.push(cap(120 + t * 80 + 8, y + 11, val, { mono: true, size: 9.5, color: g === 'seal' ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(36, 420, '约定：线性聚合假设各 channel 走不同 link 子集；k 增到注入带宽饱和后不再增益 —— MAXCHANNELS 64 是结构上限', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 428, body, { label: 'scatter-reduce 流水时序：四 rank 三步步步发一块链路不空等，填充期后稳态四链路满载；多 ring k=1/4/8 带宽项 4.72/1.18/0.59 ms 延迟项不变' }).svg();
}

/* ============================================================
 * 8.2 §6（afterHeading）— 星型 root 热点 vs ring 负载均衡 + halving 步数
 * ============================================================ */
function starVsRing() {
  const UID = 'g8p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['seal', '#f8ebe6', '#f1d8cf'], ['sealdeep', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec'], ['soft', '#c9c4b8', '#b3ada0'], ['warm', '#e8c9a8', '#d9b48c']]));

  body.push(cap(36, 24, '星型为什么不合格：root 一步扛 2(n-1)M；ring 每 rank 只发 2(n-1)/n·M（n=8，M=1 GB）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：星型（root 热点）
  body.push(zone({ x: 36, y: 48, w: 300, h: 190, tone: 'seal', label: '星型：root 热点' }));
  body.push(gradCard(UID, 'sealdeep', 131, 118, 110, 44, '#a83228', 8));
  body.push(cap(186, 136, 'root', { mono: true, size: 12, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(186, 152, '收 7 GB · 发 7 GB', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  const leaves = [[52, 84, 'r1'], [250, 84, 'r2'], [52, 196, 'r3'], [250, 196, 'r7']];
  leaves.forEach(([x, y, t], i) => {
    const n = node({ id: `s${i}`, x, y, w: 56, h: 28, role: 'data', title: t, mono: true, titleSize: 10 });
    nodes.push(n); body.push(n.svg);
    const a = anchor(x + 28, y + 14, 56, 28, 186, 140);
    const b = anchor(186, 140, 110, 44, x + 28, y + 14);
    const d = `M ${a[0].toFixed(1)} ${a[1].toFixed(1)} L ${b[0].toFixed(1)} ${b[1].toFixed(1)}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: i * 0.25 }));
    body.push(arrowHead(b[0], b[1], 186 - (x + 28), 140 - (y + 14)));
  });
  body.push(cap(186, 232, '… 共 7 个 rank 各发全量 M', { size: 8.5, anchor: 'middle' }));
  body.push(cap(186, 254, 'root 链路一步 2(n-1)M = 14 GB', { mono: true, size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(186, 270, 'n=512、7B 梯度：root 每步收发各约 6.5 TiB', { size: 9, anchor: 'middle' }));

  // 右：ring 八边环（负载均衡）
  body.push(zone({ x: 384, y: 48, w: 300, h: 190, label: 'ring：负载均衡' }));
  const cx = 534, cy = 143, R = 62;
  const centers = [];
  for (let k = 0; k < 8; k++) {
    const a = (-90 + k * 45) * Math.PI / 180;
    centers.push([cx + R * Math.cos(a), cy + R * Math.sin(a)]);
  }
  centers.forEach(([px, py], k) => {
    const n = node({ id: `g${k}`, x: px - 14, y: py - 10, w: 28, h: 20, role: 'data', title: String(k), mono: true, titleSize: 9 });
    nodes.push(n); body.push(n.svg);
  });
  for (let k = 0; k < 8; k++) {
    const [ax, ay] = centers[k], [bx, by] = centers[(k + 1) % 8];
    const p = anchor(ax, ay, 28, 20, bx, by);
    const q = anchor(bx, by, 28, 20, ax, ay);
    const d = `M ${p[0].toFixed(1)} ${p[1].toFixed(1)} L ${q[0].toFixed(1)} ${q[1].toFixed(1)}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.6, delay: k * 0.18 }));
    body.push(arrowHead(q[0], q[1], bx - ax, by - ay));
  }
  body.push(cap(534, 254, '每 rank 1.75 GB · 每步同量', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(534, 270, '达到下界 2(n-1)/n·M（式 (4)）', { size: 9, anchor: 'middle' }));

  // 底部：recursive halving 步数对照
  body.push(cap(36, 300, 'recursive halving/doubling（n=8）：步数赢、带宽不赢', { size: 10.5 }));
  body.push(cap(140, 321, 'ring', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(150, 310, 308, 14, `url(#${UID}-soft)`, 0));
  body.push(cap(466, 321, '2(n-1) = 14 步', { mono: true, size: 9 }));
  body.push(cap(140, 343, 'halving', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(150, 332, 132, 14, `url(#${UID}-warm)`, 0.2));
  body.push(cap(290, 343, '2⌈log₂n⌉ = 6 步', { mono: true, size: 9 }));
  body.push(cap(560, 321, '每 rank 字节同量级（≈2M）', { size: 9 }));
  body.push(cap(560, 343, '赢的是延迟项，不是带宽项', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sealBand(36, 362, 648, '任何可用方案必须让单 rank 发送与 n 解耦 —— 星型把流量集中到 root，违反达到下界所需的负载均衡'));

  return scene(720, 400, body, { label: '星型 root 一步收 7 GB 发 7 GB 共 14 GB 热点，ring 八边环每 rank 1.75 GB 达到下界；recursive halving 6 步对 ring 14 步赢延迟不赢带宽' }).svg();
}

/* ============================================================
 * 8.2 §7（afterHeading）— 万卡：系数趋 2 / 延迟线性 + 分层 ring 三段
 * ============================================================ */
function hierarchicalRing() {
  const UID = 'g8q';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['chip', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0'], ['warmbar', '#e8c9a8', '#d9b48c']]));

  body.push(cap(36, 24, '万卡两条路：带宽项与 n 解耦撑规模；延迟项线性涨，逼出分层 ring', { size: 12, color: 'var(--ink-soft)' }));

  // 左上：系数趋 2
  body.push(gradCard(UID, 'warm', 36, 48, 316, 104, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="70" font-size="11.5">系数 2(n-1)/n 趋 2：带宽项与 n 解耦</text>`);
  body.push(cap(100, 92, 'n=8', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(110, 82, 175, 12, `url(#${UID}-warmbar)`, 0));
  body.push(cap(293, 92, '1.75', { mono: true, size: 9 }));
  body.push(cap(100, 112, 'n=10000', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(110, 102, 200, 12, `url(#${UID}-warmbar)`, 0.2));
  body.push(cap(318, 112, '1.9998', { mono: true, size: 9 }));
  body.push(cap(52, 138, '与极限 2 仅差 0.01% —— 万卡带宽项 ≈2Mβ，撑到万卡的核心性质', { size: 9, color: 'var(--ink-faint)' }));

  // 右上：延迟项线性
  body.push(gradCard(UID, 'chip', 368, 48, 316, 104, '#cf9d92'));
  body.push(`<text class="dia-title" x="384" y="70" font-size="11.5" fill="var(--seal-deep)">延迟项 2(n-1)α 随 n 线性涨</text>`);
  body.push(cap(424, 92, 'n=8', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(434, 82, 4, 12, `url(#${UID}-seal)`, 0.3));
  body.push(cap(446, 92, '0.028 ms', { mono: true, size: 9 }));
  body.push(cap(424, 112, 'n=10000', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(434, 102, 180, 12, `url(#${UID}-seal)`, 0.5));
  body.push(cap(622, 112, '≈40 ms', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 138, '万卡下小消息的新瓶颈 → tree（8.3）与分层 ring', { size: 9, color: 'var(--ink-faint)' }));

  // 中部：分层三段
  const stage = (g, x, stroke, title, l1, l2, hot) => {
    body.push(gradCard(UID, g, x, 176, 190, 72, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="198" font-size="11"${hot ? ' fill="var(--seal-deep)"' : ''}>${title}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="216" font-size="8.5">${l1}</text>`);
    body.push(`<text class="dia-sub" x="${x + 16}" y="234" font-size="8.5"${hot ? ' fill="var(--seal-deep)"' : ''}>${l2}</text>`);
  };
  stage('cool', 36, '#aebcd2', '① 节点内 reduce-scatter', '8 rank 环 · 370.8 GB/s', '消息 M → 每 rank 持分片', false);
  stage('chip', 265, '#cf9d92', '② 机间 all-reduce', '8 个节点代表 · 50 GB/s', '消息已压到 M/8', true);
  stage('cool', 494, '#aebcd2', '③ 节点内 all-gather', '8 rank 环 · 370.8 GB/s', '分片复原成全量', false);
  body.push(`<path class="dia-edge strong" d="M 226 212 H 265"/>`);
  body.push(easePulse('M 226 212 H 265', 0.3, 1.2));
  body.push(arrowHead(265, 212, 1, 0));
  body.push(`<path class="dia-edge strong" d="M 455 212 H 494"/>`);
  body.push(easePulse('M 455 212 H 494', 0.9, 1.2));
  body.push(arrowHead(494, 212, 1, 0));
  body.push(cap(360, 270, '跨域字节压到 1/8：慢链路只承载分片（NVLink 450 / NIC 50 = 9×）', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 延迟侧对照
  body.push(cap(36, 298, '延迟侧同样省：机间环只有 8 个节点代表（教学例：8 节点 × 8 GPU = 64 rank）', { size: 10 }));
  body.push(cap(190, 319, '扁平 64 rank', { size: 9, anchor: 'end' }));
  body.push(sigBar(200, 308, 189, 12, `url(#${UID}-soft)`, 0.6));
  body.push(cap(397, 319, '2×63×α', { mono: true, size: 9 }));
  body.push(cap(190, 341, '分层 8 代表', { size: 9, anchor: 'end' }));
  body.push(sigBar(200, 330, 21, 12, `url(#${UID}-warmbar)`, 0.8));
  body.push(cap(229, 341, '2×7×α', { mono: true, size: 9 }));
  body.push(cap(480, 319, '精确时间计算与 rail 对齐、拥塞交互归 10.2', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(480, 341, '本章只立「压跨域字节 + 压跨域跳数」两条动机', { size: 9, color: 'var(--ink-faint)' }));

  // NVLS bypass
  body.push(cap(36, 368, '另一条 bypass：NVLS 把归约搬进 NVSwitch（7.1 §6），每 rank 发送从 2(n-1)/n·M 降到 M', { size: 10 }));
  body.push(cap(140, 389, 'ring', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(150, 378, 236, 14, `url(#${UID}-soft)`, 1.0));
  body.push(cap(394, 389, '4.72 ms', { mono: true, size: 9 }));
  body.push(cap(140, 411, 'NVLS', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(sigBar(150, 400, 135, 14, `url(#${UID}-seal)`, 1.2));
  body.push(cap(293, 411, '2.70 ms（n=8，M=1 GB）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(sealBand(36, 424, 648, '分层不是消除跨域流量，而是让跨域流量只承载分片；NVLS 改变「每跳必须 GPU 转发」的前提，与流量下界不矛盾'));

  return scene(720, 462, body, { label: '万卡可扩展：系数 n=8 1.75 对 n=10000 1.9998 趋 2，延迟项 0.028 对 40 ms 线性涨；分层 ring 节点内 reduce-scatter 机间 all-reduce 消息 M/8 节点内 all-gather，跨域字节省 8 倍延迟 2×7α 对 2×63α；NVLS 每 rank M 带宽项 2.70 ms' }).svg();
}

/* ============================================================
 * 8.3 §2（afterHeading）— 对数步数 vs 线性步数：三组延迟项对照
 * ============================================================ */
function treeLatency() {
  const UID = 'g8r';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['tree', '#e8c9a8', '#d9b48c'], ['ring', '#c9c4b8', '#b3ada0'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, '对数步数对线性步数：tree 延迟项 2⌈log₂n⌉α，ring 2(n-1)α（α=2 μs 教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  // 三组面板：组内按比例（大者封顶 160px），组间不同标尺
  const groups = [
    ['n = 8', 12, 28, '3/7', '12 μs', '28 μs'],
    ['n = 1024', 40, 4092, '≈102×', '40 μs', '4092 μs'],
    ['n = 24576', 60, 98300, '≈1638×', '60 μs', '98300 μs ≈ 98 ms'],
  ];
  groups.forEach(([title, tv, rv, ratio, tlab, rlab], i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, 'panel', x, 48, 200, 210, '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + 16}" y="72" font-size="12">${title}</text>`);
    body.push(cap(x + 184, 72, ratio, { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
    const tw = Math.max(3, (tv / rv) * 160);
    body.push(cap(x + 16, 100, 'tree', { mono: true, size: 9 }));
    body.push(sigBar(x + 16, 106, tw, 14, `url(#${UID}-tree)`, i * 0.2));
    body.push(cap(x + 16, 136, tlab, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 162, 'ring', { mono: true, size: 9 }));
    body.push(sigBar(x + 16, 168, 160, 14, `url(#${UID}-ring)`, 0.3 + i * 0.2));
    body.push(cap(x + 16, 198, rlab, { mono: true, size: 9.5, color: 'var(--ink-soft)' }));
    body.push(cap(x + 16, 226, '延迟项 = 步数 × α', { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(x + 16, 242, i === 0 ? '步数 2×3 对 2×7' : i === 1 ? '步数 2×10 对 2×1023' : '树深 15 · 步数 2×24575', { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 276, '组内按比例、组间不同标尺；差距随 n 拉大 —— 对数 vs 线性是 tree 在大规模小消息下的全部优势来源', { size: 9.5, color: 'var(--ink-faint)' }));

  // blog 实测卡
  body.push(gradCard(UID, 'ok', 36, 292, 648, 56, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="314" font-size="11.5">Summit 24576 GPU 实测：延迟最高 180× 改善（blog 逐字「up to 180x improvement at 24k GPUs」）</text>`);
  body.push(`<text class="dia-sub" x="52" y="334" font-size="9">端到端实测（含带宽项与 fabric 交互）≠ 纯延迟项比值（理想约 1638×）—— 两个数的含义不同，勿混</text>`);

  body.push(sealBand(36, 360, 648, '带宽项两者同量级（8.2 §6）：tree 赢的只是延迟项；大消息谁赢要看实测带宽差，交叉临界见 §4'));

  return scene(720, 398, body, { label: 'tree 对 ring 延迟项三组对照：n=8 12 对 28 μs、n=1024 40 对 4092 μs 约 102 倍、n=24576 60 对 98300 μs；blog Summit 实测 180 倍为端到端非纯延迟比 1638 倍' }).svg();
}

/* ============================================================
 * 8.3 §3（block 0）— 12-rank 双二叉树（mirror 互补）
 * ============================================================ */
function doubleBinaryTree() {
  const UID = 'g8g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '双二叉树（12-rank mirror 例，trees.cc 注释）：没有 rank 在两棵树都是内部节点 —— 各处理 M/2', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, cx, cy, role, label) => {
    const n = node({ id, x: cx - 16, y: cy - 12, w: 32, h: 24, role, title: label ?? id.replace('t', ''), mono: true, titleSize: 10 });
    nodes.push(n); body.push(n.svg);
    return [cx, cy];
  };
  const ln = (a, b, dl) => {
    const d = `M ${a[0]} ${a[1] + 12} L ${b[0]} ${b[1] - 12}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (dl !== null) body.push(pathPulse(d, { dur: 1.4, delay: dl }));
    body.push(arrowHead(b[0], b[1] - 12, b[0] - a[0], b[1] - a[1]));
  };
  const hz = (a, b, dl) => {
    const d = `M ${a[0] + 16} ${a[1]} H ${b[0] - 16}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    if (dl !== null) body.push(pathPulse(d, { dur: 1.4, delay: dl }));
    body.push(arrowHead(b[0] - 16, b[1], b[0] - a[0], 0));
  };

  // 第一棵：内部节点 = 偶数 rank
  body.push(zone({ x: 36, y: 48, w: 320, h: 240, label: '第一棵（btree）：内部节点全是偶数 rank' }));
  const T1 = {
    0: mk('t0', 70, 84, 'attn'), 8: mk('t8', 250, 84, 'attn'), 4: mk('t4', 110, 136, 'attn'),
    2: mk('t2', 70, 188, 'attn'), 6: mk('t6', 150, 188, 'attn'), 10: mk('t10', 250, 188, 'attn'),
    1: mk('t1', 54, 240, 'plain'), 3: mk('t3', 92, 240, 'plain'), 5: mk('t5', 128, 240, 'plain'),
    7: mk('t7', 172, 240, 'plain'), 9: mk('t9', 228, 240, 'plain'), 11: mk('t11', 272, 240, 'plain'),
  };
  hz(T1[0], T1[8], 0.2);
  ln(T1[0], T1[4], 0); ln(T1[4], T1[2], null); ln(T1[4], T1[6], 0.5);
  ln(T1[8], T1[10], 0.5); ln(T1[2], T1[1], null); ln(T1[2], T1[3], null);
  ln(T1[6], T1[5], null); ln(T1[6], T1[7], null); ln(T1[10], T1[9], null); ln(T1[10], T1[11], 1.1);

  // 第二棵：mirror，内部节点 = 奇数 rank（root 11）
  body.push(zone({ x: 380, y: 48, w: 304, h: 240, label: '第二棵（mirror）：内部节点全是奇数 rank' }));
  const T2 = {
    3: mk('t3b', 418, 84, 'proj', '3'), 11: mk('t11b', 598, 84, 'proj', '11'), 7: mk('t7b', 558, 136, 'proj', '7'),
    1: mk('t1b', 418, 188, 'proj', '1'), 5: mk('t5b', 518, 188, 'proj', '5'), 9: mk('t9b', 598, 188, 'proj', '9'),
    0: mk('t0b', 400, 240, 'plain', '0'), 2: mk('t2b', 440, 240, 'plain', '2'), 4: mk('t4b', 496, 240, 'plain', '4'),
    6: mk('t6b', 540, 240, 'plain', '6'), 8: mk('t8b', 576, 240, 'plain', '8'), 10: mk('t10b', 620, 240, 'plain', '10'),
  };
  // mirror root 边：11.left → 3.right，走 434..582 卡间间隙（不穿卡），箭头指向 3（11→3 方向）
  const mroot = 'M 582 84 H 434';
  body.push(`<path class="dia-edge" d="${mroot}"/>`);
  body.push(pathPulse(mroot, { dur: 1.4, delay: 0.3 }));
  body.push(arrowHead(434, 84, -1, 0));
  ln(T2[11], T2[7], 0.6); ln(T2[3], T2[1], null); ln(T2[7], T2[5], null); ln(T2[7], T2[9], 0.9);
  ln(T2[1], T2[0], null); ln(T2[1], T2[2], null); ln(T2[5], T2[4], null); ln(T2[5], T2[6], null);
  ln(T2[9], T2[8], null); ln(T2[9], T2[10], 1.2);

  body.push(cap(36, 306, '朱砂 = 第一棵内部（偶数）· 蓝 = 第二棵内部（奇数）· 纸面 = 叶子 —— 每 rank 至多在一棵树当内部节点', { size: 9.5 }));
  body.push(cap(36, 328, '单树缺陷：内部节点发 3D（上行 D + 下行 2D）、叶子发 D，root 收 2D 热点 —— 每 rank 可达 3M，带宽不最优', { size: 9.5 }));
  body.push(sunkBand(36, 336, 648, '双树：各处理 D = M/2，每 rank ≤ 3D + D = 2M —— 与 ring 主导项相同（差 2M/n），带宽最优且延迟 O(log n)', { size: 9.5, mono: false, color: 'var(--seal-deep)' }));
  body.push(cap(36, 376, 'n=8, M=1 GB：双树 ≈2 GB 对 ring 1.75 GB（差 0.25 GB = 2M/n）；ncclGetDtree：偶 mirror / 奇 shift（trees.cc L90）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: '12-rank 双二叉树：第一棵内部节点为偶数 rank，mirror 第二棵内部节点为奇数 rank，互补无重叠，各处理一半数据每 rank 至多 3D 加 D 等于 2M 带宽最优' }).svg();
}

/* ============================================================
 * 8.3 §4（afterHeading）— ring/tree 交叉 M*（实测带宽差才有交叉）
 * ============================================================ */
function ringTreeCrossover() {
  const UID = 'g8h';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'ring/tree 交叉 M*：理想模型带宽项相同、无交叉 —— 交叉必须来自实测有效带宽差', { size: 12, color: 'var(--ink-soft)' }));

  // 坐标轴：x = M (MB) 0..4 → 100..660；y = T (μs) 0..80 → 310..90
  const X = (m) => 100 + m * 140;
  const Y = (t) => 310 - t * 2.75;
  body.push(`<line class="dia-edge strong" x1="100" y1="310" x2="660" y2="310"/>`);
  body.push(arrowHead(660, 310, 1, 0));
  body.push(`<line class="dia-edge strong" x1="100" y1="310" x2="100" y2="90"/>`);
  body.push(arrowHead(100, 90, 0, -1));
  for (let m = 0; m <= 4; m++) {
    body.push(`<line class="dia-edge" x1="${X(m)}" y1="305" x2="${X(m)}" y2="315"/>`);
    body.push(cap(X(m), 328, String(m), { mono: true, size: 9, anchor: 'middle' }));
  }
  for (let t = 0; t <= 80; t += 20) {
    body.push(`<line class="dia-edge" x1="95" y1="${Y(t)}" x2="100" y2="${Y(t)}"/>`);
    body.push(cap(92, Y(t) + 3, String(t), { mono: true, size: 9, anchor: 'end' }));
  }
  body.push(cap(660, 344, 'M (MB)', { size: 9.5, anchor: 'end' }));
  body.push(cap(100, 78, 'T (μs)', { size: 9.5 }));

  // T_ring = 28 + 4.7195·M；T_tree = 12 + 13.4615·M（μs, M in MB）
  body.push(`<path d="M 100 ${Y(28)} L 660 ${Y(28 + 4 * 4.7195)}" fill="none" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(`<path d="M 100 ${Y(12)} L 660 ${Y(12 + 4 * 13.4615)}" fill="none" stroke="var(--ink-soft)" stroke-width="2"/>`);
  body.push(cap(656, Y(28 + 4 * 4.7195) - 8, 'ring', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(656, Y(12 + 4 * 13.4615) - 8, 'tree', { mono: true, size: 10, anchor: 'end', color: 'var(--ink-soft)' }));
  body.push(cap(108, Y(28) - 6, '28 μs', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(108, Y(12) + 14, '12 μs', { mono: true, size: 8.5, color: 'var(--ink-soft)' }));

  // 交叉点 M* = 1.83 MB, T ≈ 36.6 μs
  const mx = X(1.83), my = Y(36.64);
  body.push(`<path class="dia-edge dash" d="M ${mx} ${my} V 310"/>`);
  body.push(`<path class="dia-edge dash" d="M 100 ${my} H ${mx}"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="${mx}" cy="${my}" r="4.5" fill="var(--seal)"/></g>`);
  body.push(easePulse(`M 100 ${my} H ${mx}`, 1.0, 1.6));
  body.push(cap(108, my - 6, 'T ≈ 36.6 μs', { mono: true, size: 8.5 }));
  body.push(cap(mx, 344, 'M* ≈ 1.83 MB', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(200, 150, 'M < M*：tree 赢', { size: 10, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(200, 166, '（延迟项主导）', { size: 9, anchor: 'middle' }));
  body.push(cap(540, 250, 'M > M*：ring 赢', { size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(540, 266, '（实测带宽项主导）', { size: 9, anchor: 'middle' }));
  body.push(cap(100, 364, '斜率 = 2(n-1)/n·β_eff：ring 1/370.8 GB/s 对 tree 1/130 GB/s（教学假设，示意 tree 实测折扣；真实值以 nccl-tests 为准）', { size: 9.5 }));

  body.push(sunkBand(36, 374, 648, 'M* = n(n-1-log₂n)·α / ((n-1)·Δβ)（式 2）；n=8, α=2 μs, Δβ = 4.995e-12 s/B → M* ≈ 1.83 MB', { size: 10 }));
  body.push(cap(36, 416, '前提 Δβ > 0：理想模型 Δβ = 0 除零、M* 无定义 —— 「从纯 α-β 凭空解 M*」是坑（带宽项相消、方程与 M 无关）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 432, '三临界勿混：M* 1.83 MB（算法间）≠ M_c 5.93 MB（ring 内部两项，8.1）≠ C* 667.4 KB（协议间，8.4）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 440, body, { label: 'ring 与 tree 时间随消息尺寸直线：ring 截距 28 μs 斜率小，tree 截距 12 μs 斜率大，交点 M* 约 1.83 MB 处 36.6 μs，小消息 tree 赢大消息 ring 赢，交叉来自实测带宽差' }).svg();
}

/* ============================================================
 * 8.3 §5（afterHeading）— binomial / k-ary / 分层 tree 变体取舍
 * ============================================================ */
function karyVariants() {
  const UID = 'g8s';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['chip', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, '树形变体各占一个位置：k 越大延迟越低、incast 越重；双二叉树是 k=2 的带宽最优构造', { size: 12, color: 'var(--ink-soft)' }));

  // binomial 卡
  body.push(gradCard(UID, 'warm', 36, 48, 208, 168, '#cbb98d'));
  body.push(`<text class="dia-title" x="52" y="70" font-size="12">binomial tree</text>`);
  body.push(`<text class="dia-sub" x="52" y="88" font-size="9">root 有 log₂n 个孩子、各发部分和 M</text>`);
  const rt = node({ id: 'bt', x: 118, y: 100, w: 44, h: 24, role: 'attn', title: 'root', mono: true, titleSize: 9.5 });
  nodes.push(rt); body.push(rt.svg);
  [[62, 140], [118, 140], [174, 140]].forEach(([x, y], i) => {
    const lf = node({ id: `bl${i}`, x, y, w: 44, h: 22, role: 'data', title: 'M', mono: true, titleSize: 9 });
    nodes.push(lf); body.push(lf.svg);
    const d = `M ${x + 22} ${y} L 140 124`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: i * 0.45 }));
    if (i === 1) body.push(arrowHead(140, 124, 0, -1));
  });
  body.push(cap(140, 180, 'reduce 时 root 收 M·log₂n', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(140, 196, 'n=8 即 3M —— root 负载随 log n 涨', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(140, 210, 'reduce/broadcast 常用；all-reduce 用双树补带宽', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  // k-ary 卡
  body.push(gradCard(UID, 'cool', 260, 48, 208, 168, '#aebcd2'));
  body.push(`<text class="dia-title" x="276" y="70" font-size="12">k-ary tree</text>`);
  body.push(`<text class="dia-sub dia-mono" x="276" y="88" font-size="9">树深 ⌈log_k n⌉ · 延迟项 2⌈log_k n⌉α</text>`);
  body.push(gradCard(UID, 'chip', 276, 100, 176, 30, '#cf9d92', 6));
  body.push(cap(364, 119, 'k 大 → 延迟低 · k 路 incast 带宽差', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'ok', 276, 138, 176, 30, '#a9bfa9', 6));
  body.push(cap(364, 157, 'k 小 → 延迟高 · 带宽好', { size: 8.5, anchor: 'middle' }));
  body.push(cap(276, 188, '归约上行：内部节点从 k 个孩子各收 D', { size: 8.5 }));
  body.push(cap(276, 204, 'k>2 用延迟换带宽，适合更小消息/更高延迟链路', { size: 8.5, color: 'var(--ink-faint)' }));

  // 分层 tree 卡
  body.push(gradCard(UID, 'ok', 484, 48, 200, 168, '#a9bfa9'));
  body.push(`<text class="dia-title" x="500" y="70" font-size="11.5">NVLink-aware 分层 tree</text>`);
  body.push(`<text class="dia-sub" x="500" y="88" font-size="9">节点内 tree + 机间 tree 两层</text>`);
  body.push(cap(500, 110, '节点内：每节点 ppn 个 rank 走 intraLat', { size: 8.5 }));
  body.push(cap(500, 126, '机间：n_node 个代表走 log₂(n_node) 层 interLat', { size: 8.5 }));
  body.push(cap(500, 148, '2×((ppn−1)·intraLat', { mono: true, size: 8 }));
  body.push(cap(500, 162, '+ log2i(nNodes)·interLat)　tree.cc L58', { mono: true, size: 8 }));
  body.push(cap(500, 184, '节点内 NVLink 370.8 GB/s、机间 NIC 50 GB/s（9×）', { size: 8.5 }));
  body.push(cap(500, 200, '分层把慢链路的使用压到节点代表之间', { size: 8.5, color: 'var(--ink-faint)' }));

  // 取舍谱
  body.push(cap(36, 244, '取舍谱：延迟 ↔ 带宽（双二叉树占带宽最优端）', { size: 10.5 }));
  body.push(`<line class="dia-edge strong" x1="60" y1="278" x2="660" y2="278"/>`);
  body.push(arrowHead(660, 278, 1, 0));
  body.push(gradCard(UID, 'warm', 100, 266, 150, 24, '#cbb98d', 6));
  body.push(cap(175, 282, '双二叉树 k=2', { size: 9, anchor: 'middle', weight: '650' }));
  body.push(cap(175, 306, '带宽最优 + O(log n) 延迟（命题 1）', { size: 8.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'chip', 430, 266, 150, 24, '#cf9d92', 6));
  body.push(cap(505, 282, 'k-ary k>2', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(505, 306, '延迟更低 · incast 更重、带宽更差', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(60, 306, '带宽好', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealBand(36, 324, 648, '分层 tree 的 fabric 工程（rail 对齐、跨机树排列、SHARP/CollNet）归 10.2；NVLS_TREE 多节点变体归 8.4', { h: 40 }));
  body.push(cap(48, 357, 'NCCL 的 btree 模式本质是 k=2 的位模式实现（trees.cc ncclGetBtree）', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 376, body, { label: '树形变体：binomial root 收 M log₂n（n=8 即 3M），k-ary k 大延迟低 incast 重、k 小带宽好，分层 tree 节点内 intraLat 机间 log₂n_node 层 interLat；双二叉树 k=2 带宽最优' }).svg();
}

/* ============================================================
 * 8.3 §6（afterHeading）— NCCL 算法选择：算预估时间取最小
 * ============================================================ */
function algoSelect() {
  const UID = 'g8t';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 24, 'NCCL 怎么选：对每个（算法, 协议）组合算预估时间，取最小（tuning.cc L153）', { size: 12, color: 'var(--ink-soft)' }));

  const a = node({ id: 'a', x: 36, y: 48, w: 220, h: 52, role: 'data', title: '候选算法 × 协议', sub: 'Ring/Tree/NVLS/NVLS_TREE/CollNet/PAT × 三协议', titleSize: 11, subSize: 7 });
  const b = node({ id: 'b', x: 300, y: 48, w: 180, h: 52, role: 'op', title: 'cost model 预估时间', sub: 'α-β 形态（§4）', titleSize: 11, subSize: 8.5 });
  nodes.push(a, b); body.push(a.svg, b.svg);
  body.push(gradCard(UID, 'seal', 524, 48, 160, 52, '#a83228'));
  body.push(cap(604, 70, '取最小 timeUs', { size: 11.5, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(604, 88, 'ncclTuningSelectBestTuning', { mono: true, size: 7, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's', arrow: false }));
  body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  body.push(edge(b, [524, 74], { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 't', arrow: false }));
  body.push(arrowHead(524, 74, 1, 0));

  // 四条选择规律：左条件/右选择
  const rules = [
    ['warm', '#cbb98d', '小消息 · 延迟主导', 'tree（O(log n) 延迟）或 NVLS（约 2 跳，7.1 §6）'],
    ['cool', '#aebcd2', '大消息 · 带宽主导', 'ring（实测带宽最优）或 NVLS（每 rank 发送 M，域内）'],
    ['ok', '#a9bfa9', 'NVLink 域内有 NVLS', '优先 NVLS（网内归约 bypass）'],
    ['blue', '#9fb0c6', '跨机', 'ring/tree 分层（fabric 工程归 10.2）'],
  ];
  rules.forEach(([g, stroke, cond, pick], i) => {
    const y = 124 + i * 52;
    body.push(gradCard(UID, g, 36, y, 648, 44, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 27}" font-size="12">${cond}</text>`);
    body.push(`<text class="dia-sub" x="668" y="${y + 27}" text-anchor="end" font-size="10">${pick}</text>`);
  });

  body.push(cap(36, 350, 'ring/tree 切换的定量依据是 M* ≈ 1.83 MB（命题 2）；NCCL_ALGO / NCCL_PROTO 可强制指定（cost_model.cc L365-379）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 362, body, { label: 'NCCL 算法选择：候选算法乘协议经 cost model 预估时间取最小 timeUs；小消息 tree 或 NVLS、大消息 ring 或 NVLS、域内优先 NVLS、跨机分层；M* 1.83 MB 为 ring tree 切换依据' }).svg();
}

/* ============================================================
 * 8.4 §2（block 0）— ncclCommInitRank 初始化全流程
 * ============================================================ */
function ncclInitFlow() {
  const UID = 'g8i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['chip', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 24, 'ncclCommInitRank 全流程：建组拆成异步 job 链 —— 拓扑 → 路径 → 图搜索 → transport → devComm（2.32.7-1）', { size: 12, color: 'var(--ink-soft)' }));

  const a = node({ id: 'a', x: 36, y: 48, w: 190, h: 44, role: 'proj', title: 'ncclCommInitRank', sub: 'init.cc L3071 · 公共 API', mono: true, titleSize: 11, subSize: 8 });
  const b = node({ id: 'b', x: 270, y: 48, w: 190, h: 44, role: 'op', title: 'InitRankDev → Func', sub: 'L2975 / L2229 · 异步 job', mono: true, titleSize: 10.5, subSize: 8 });
  const bs = node({ id: 'bs', x: 514, y: 48, w: 170, h: 44, role: 'norm', title: 'bootstrapInit', sub: 'L2314 · 带外 allgather TCP', mono: true, titleSize: 10.5, subSize: 7.5 });
  nodes.push(a, b, bs); body.push(a.svg, b.svg, bs.svg);
  body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'j0', arrow: false }));
  body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  body.push(edge(b, bs, { nodes, pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 'j1', arrow: false }));
  body.push(arrowHead(bs.left[0], bs.left[1], 1, 0));
  body.push(`<path class="dia-edge" d="M 365 92 V 120"/>`);
  body.push(pathPulse('M 365 92 V 120', { dur: 1.0, delay: 0.6 }));
  body.push(arrowHead(365, 120, 0, 1));

  body.push(zone({ x: 36, y: 120, w: 648, h: 150, label: 'initTransportsRank（init.cc L1219）—— 初始化主体' }));
  const stages = [
    ['拓扑检测', 'NVML/PCI → XML → topo', 'warm', '#cbb98d', 'topo.cc L1994'],
    ['路径计算', 'PATH 梯子 + 带宽', 'cool', '#aebcd2', 'paths.cc'],
    ['图搜索', 'ring/tree/collNet/nvls', 'chip', '#cf9d92', 'search.cc L1245'],
    ['transport 建立', 'canConnect → setup', 'blue', '#9fb0c6', 'init.cc L1957'],
    ['devComm', 'host→device 拷贝', 'ok', '#a9bfa9', 'L2076 / L847'],
  ];
  const sn = stages.map(([title, sub, g, stroke, fl], i) => {
    const x = 52 + i * 124;
    body.push(gradCard(UID, g, x, 156, 116, 64, stroke, 8));
    body.push(`<text class="dia-title" x="${x + 58}" y="182" text-anchor="middle" font-size="10.5">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 58}" y="200" text-anchor="middle" font-size="7.5">${sub}</text>`);
    body.push(cap(x + 58, 236, fl, { mono: true, size: 7.5, anchor: 'middle' }));
    return { left: [x, 188], right: [x + 116, 188] };
  });
  for (let i = 0; i < 4; i++) {
    body.push(`<path class="dia-edge" d="M ${sn[i].right[0]} 188 H ${sn[i + 1].left[0]}"/>`);
    body.push(pathPulse(`M ${sn[i].right[0]} 188 H ${sn[i + 1].left[0]}`, { dur: 1.1, delay: 0.5 + i * 0.3 }));
    body.push(arrowHead(sn[i + 1].left[0], 188, 1, 0));
  }
  body.push(cap(52, 258, 'SM90_NVLINK_BW 20.6 / SM100 40.1（模型值与 raw 25/50 分开用）· ringGraph maxChannels 32 · treeGraph 取 ring nChannels', { size: 8.5 }));

  body.push(sunkBand(36, 280, 648, '图搜索 ncclTopoCompute 逐算法缓存；ncclTopoGraph 持 bwIntra/bwInter/nChannels —— 8.2/8.3 带宽计算的代码载体', { size: 9.5, mono: false }));
  body.push(cap(36, 320, '路径梯子：PATH_NVL 1 / NVB 2 / C2C 3 / PIX 4 / PXB 5 / PXN 7 / PHB 8 / SYS 9（越小越近）—— transport 选择与 LL128 门控用', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 330, body, { label: 'ncclCommInitRank 经异步 job 链分 bootstrap 带外 allgather 与 initTransportsRank 五阶段：拓扑检测、路径计算、逐算法图搜索、transport 建立、devComm 拷贝' }).svg();
}

/* ============================================================
 * 8.4 §4（afterHeading）— transport 四件套 + NVLS 独立 + 延迟
 * ============================================================ */
function transportArchitecture() {
  const UID = 'g8j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['chip', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228'], ['warmbar', '#e8c9a8', '#d9b48c'], ['soft', '#c9c4b8', '#b3ada0']]));

  body.push(cap(36, 24, 'transport 四件套：原语是语义、链路是放置 —— canConnect 按拓扑逐一试，NVLS 独立路径不在表', { size: 12, color: 'var(--ink-soft)' }));

  const src = node({ id: 'src', x: 36, y: 64, w: 150, h: 64, role: 'data', title: 'rank 对 (src, dst)', sub: 'communicator 放置决定路径', titleSize: 11, subSize: 8 });
  const cc = node({ id: 'cc', x: 230, y: 64, w: 130, h: 64, role: 'op', title: 'canConnect', sub: '按拓扑逐一试', mono: true, titleSize: 11, subSize: 8.5 });
  nodes.push(src, cc); body.push(src.svg, cc.svg);
  body.push(edge(src, cc, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 's', arrow: false }));
  body.push(arrowHead(cc.left[0], cc.left[1], 1, 0));

  const cards = [
    ['p2p · NVLink/PCIe 直访', 'p2pMap L358 · cudaIpcOpenMemHandle · useRead', 'warm', '#cbb98d'],
    ['shm · 同机共享内存', 'P2P 不可行（ACS/IOMMU）· proxy 线程拷贝', 'cool', '#aebcd2'],
    ['net · 跨机 RDMA/socket', 'GDR 协商 · sendProxyProgress L1327', 'blue', '#9fb0c6'],
    ['collNet · IB SHARP 链', 'sharedBuffersInit L416 · 部署归 10.2', 'ok', '#a9bfa9'],
  ];
  cards.forEach(([title, sub, g, stroke], i) => {
    const y = 48 + i * 60;
    body.push(gradCard(UID, g, 410, y, 274, 52, stroke, 8));
    body.push(`<text class="dia-title" x="426" y="${y + 22}" font-size="10.5">${title}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="426" y="${y + 40}" font-size="7.5">${sub}</text>`);
    const d = `M 360 96 C 385 96, 385 ${y + 26}, 410 ${y + 26}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: 0.3 + i * 0.3 }));
    body.push(arrowHead(410, y + 26, 1, 0));
  });

  body.push(zone({ x: 36, y: 170, w: 324, h: 118, tone: 'seal', label: 'NVLS 独立路径（不在 ncclTransports[]）' }));
  body.push(gradCard(UID, 'chip', 52, 204, 292, 52, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="198" y="226" text-anchor="middle" font-size="10.5">NVLS · NVSwitch 网内归约</text>`);
  body.push(`<text class="dia-sub dia-mono" x="198" y="244" text-anchor="middle" font-size="7.5">nvls.cc / multicast.cc · cuMulticastCreate L270</text>`);
  body.push(`<path class="dia-edge dash" d="M 295 128 C 295 158, 352 162, 352 188 C 352 200, 344 196, 340 204"/>`);
  body.push(arrowHead(340, 204, 0, 1));
  body.push(cap(240, 160, '网内归约 ≠ 点对点搬运', { size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 312, 'transport 每跳硬件延迟（ring + Simple，cost_model.cc hwLatencies 校准值）：', { size: 10.5 }));
  const lats = [['NVLink', 3.4, 'seal', '3.4 μs'], ['PCI', 5.7, 'warmbar', '5.7 μs（1.7×）'], ['NET', 14.0, 'soft', '14.0 μs（≈4.1× NVLink）']];
  lats.forEach(([lab, t, g, val], i) => {
    const y = 324 + i * 22;
    body.push(cap(130, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(sigBar(140, y, t * 26, 14, `url(#${UID}-${g})`, i * 0.2));
    body.push(cap(140 + t * 26 + 8, y + 11, val, { mono: true, size: 9.5 }));
  });
  body.push(cap(400, 335, '「高频集合留 NVLink 域内」的延迟侧定量依据', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(400, 357, '（带宽侧 9× 差见 7.2 §7）', { size: 9.5 }));
  body.push(cap(36, 392, '约定：3.4/5.7/14.0 μs 是 NCCL 内置校准常数，与教学假设 α=2 μs 不混；真实值随平台/驱动变，以实测为准', { size: 9.5 }));

  return scene(720, 408, body, { label: 'transport 选择：rank 对经 canConnect 按拓扑分到 p2p shm net collNet 四件套，NVLS 网内归约走独立路径；每跳延迟 NVLink 3.4 PCI 5.7 NET 14.0 μs' }).svg();
}

/* ============================================================
 * 8.4 §5（block 1）— proxy 线程：GDR 控制面 vs 非 GDR 数据面
 * ============================================================ */
function proxyGdr() {
  const UID = 'g8k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['chip', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['op', '#f0f0f4', '#e2e2ea']]));

  body.push(cap(36, 24, 'proxy 线程：GPU kernel 调不了 NIC 的 host 侧 API —— GDR 下只做控制面，非 GDR 还做数据面', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 11) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="${y + (sub ? h / 2 - 4 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="8.5">${sub}</text>`);
    return { left: [x, y + h / 2], right: [x + w, y + h / 2] };
  };

  // GDR 路径
  body.push(cap(36, 60, 'GDR 路径：数据面零拷贝', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  const k = card('chip', 36, 72, 120, 48, '#cf9d92', 'GPU kernel', '写数据');
  const h = card('warm', 200, 72, 140, 48, '#cbb98d', 'GPU HBM 缓冲', 'NCCL_STEPS 8 槽');
  const n = card('cool', 384, 72, 110, 48, '#aebcd2', 'NIC', 'RDMA READ');
  const f = card('blue', 538, 72, 146, 48, '#9fb0c6', 'fabric', '远端 GPU HBM');
  [[k, h, 0], [h, n, 0.5], [n, f, 1.0]].forEach(([a2, b2, dl], i) => {
    const d = `M ${a2.right[0]} ${a2.right[1]} H ${b2.left[0]}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.3, delay: dl }));
    body.push(arrowHead(b2.left[0], b2.left[1], 1, 0));
  });
  body.push(cap(362, 66, 'RDMA READ', { mono: true, size: 7.5, anchor: 'middle' }));
  const px = card('op', 200, 150, 140, 40, '#b6b6c4', 'proxy 线程', '只提交 + 轮询', 10.5);
  body.push(`<path class="dia-edge dash" d="M 270 150 V 120"/>`);
  body.push(arrowHead(270, 120, 0, -1));
  body.push(cap(280, 138, 'posted', { mono: true, size: 8 }));
  body.push(`<path class="dia-edge dash" d="M 340 170 C 380 170, 439 150, 439 120"/>`);
  body.push(arrowHead(439, 120, 0, -1));
  body.push(cap(400, 186, 'isend / test（done++）', { size: 8, anchor: 'middle' }));
  body.push(cap(36, 206, 'proxy 只提交描述符不拷数据 —— NIC 经 RDMA 直读 GPU HBM（GDR 硬件机制归 9.2）', { size: 9.5 }));

  // 非 GDR 路径
  body.push(cap(36, 236, '非 GDR 路径（host bounce）：多一次 D2H + CPU 拷贝', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  const k2 = card('chip', 36, 248, 110, 48, '#cf9d92', 'GPU kernel', null, 10.5);
  const h2 = card('warm', 180, 248, 120, 48, '#cbb98d', 'GPU HBM', null, 10.5);
  const hb = card('blue', 334, 248, 130, 48, '#9fb0c6', 'host 缓冲', 'D2H 落地', 10.5);
  const n2 = card('cool', 498, 248, 90, 48, '#aebcd2', 'NIC', null, 10.5);
  const f2 = card('blue', 622, 248, 62, 48, '#9fb0c6', 'fabric', null, 9.5);
  [[k2, h2, 1.3], [h2, hb, 1.6], [hb, n2, 1.9], [n2, f2, 2.2]].forEach(([a2, b2, dl], i) => {
    const d = `M ${a2.right[0]} ${a2.right[1]} H ${b2.left[0]}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.2, delay: dl }));
    body.push(arrowHead(b2.left[0], b2.left[1], 1, 0));
  });
  body.push(cap(317, 244, 'proxy 拷贝', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 312, '数据面也经 proxy 线程拷贝（shm 同）—— 带宽延迟都差', { size: 9.5 }));

  // 三计数器状态机
  body.push(cap(36, 340, 'net 进度状态机（sendProxyProgress L1327）：三计数器在 8 个缓冲槽上轮转', { size: 10.5 }));
  const c1 = card('op', 36, 352, 140, 36, '#b6b6c4', 'posted', '向 GPU 发布可写槽', 10.5);
  const c2 = card('cool', 220, 352, 140, 36, '#aebcd2', 'transmitted', '向 NIC 提交 isend/irecv', 10.5);
  const c3 = card('ok', 404, 352, 140, 36, '#a9bfa9', 'done', 'test 轮询到完成', 10.5);
  [[c1, c2, 2.4], [c2, c3, 2.7]].forEach(([a2, b2, dl], i) => {
    const d = `M ${a2.right[0]} ${a2.right[1]} H ${b2.left[0]}`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.0, delay: dl }));
    body.push(arrowHead(b2.left[0], b2.left[1], 1, 0));
  });
  body.push(cap(684, 366, 'NCCL_STEPS = 8', { mono: true, size: 9, anchor: 'end' }));
  body.push(cap(684, 382, 'maxDepth 防槽位覆写', { size: 8.5, anchor: 'end' }));

  return scene(720, 404, body, { label: 'GDR 路径 GPU kernel 写 HBM 缓冲后 NIC 经 RDMA 直读零拷贝，proxy 只提交描述符与轮询；非 GDR 多一次 proxy D2H 拷贝到 host 缓冲；posted transmitted done 三计数器八槽轮转' }).svg();
}

/* ============================================================
 * 8.4 §6（block 2）— LL / LL128 / Simple 三协议 line 布局
 * ============================================================ */
function protocolLines() {
  const UID = 'g8l';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#e8c9a8', '#d9b48c'], ['seal', '#c4503f', '#a83228'], ['cool', '#e9edf2', '#d9e1ea'], ['soft', '#c9c4b8', '#b3ada0']]));

  body.push(cap(36, 24, '三协议 line 布局：同步开销与带宽利用率不可兼得 —— flag 跟在 data 后，flag 即同步', { size: 12, color: 'var(--ink-soft)' }));

  // LL 16B line
  body.push(cap(36, 90, 'LL · 16 B line', { mono: true, size: 10.5, weight: '650' }));
  const ll = [['data1 4B', 'warm'], ['flag1 4B', 'seal'], ['data2 4B', 'warm'], ['flag2 4B', 'seal']];
  ll.forEach(([lab, g], i) => {
    body.push(`<rect x="${170 + i * 80}" y="72" width="80" height="28" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(170 + i * 80 + 40, 90, lab, { mono: true, size: 8, anchor: 'middle', color: g === 'seal' ? '#fdfcf9' : 'var(--ink-soft)' }));
  });
  body.push(cap(510, 90, 'η = 8/16 = 50%', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(170, 116, 'readLL 自旋等 flag1==flag && flag2==flag —— 无独立 fence，省 proxy 往返（延迟最低）', { size: 9 }));

  // LL128 128B line
  body.push(cap(36, 166, 'LL128 · 128 B line', { mono: true, size: 10.5, weight: '650' }));
  body.push(`<rect x="170" y="148" width="450" height="28" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(395, 166, 'data 15×8B = 120B', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(`<rect x="620" y="148" width="30" height="28" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(635, 166, 'flag', { mono: true, size: 7, anchor: 'middle', color: '#fdfcf9' }));
  body.push(cap(170, 192, 'η = 93.75% · 需 128B 写原子性，仅 NVLink 保证（门控 intra ≤ PATH_NVB，勿绕过）', { size: 9 }));

  // Simple 512B grain
  body.push(cap(36, 242, 'Simple · 512 B grain', { mono: true, size: 10.5, weight: '650' }));
  body.push(`<rect x="170" y="224" width="480" height="28" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="1.1"/>`);
  body.push(cap(410, 242, '无 per-line flag · 全数据（同步 = proxy + fence + connFifo step）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(660, 242, 'η → 1', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(170, 268, '大消息 flag 开销摊薄趋零、满带宽；代价每跳延迟最高（Simple 3.4 μs vs LL 0.6 μs）', { size: 9 }));

  // 带宽项对比
  body.push(cap(36, 296, 'M=1 GB, n=8 ring（C=1.75 GB）带宽项：', { size: 10.5 }));
  const rows = [['LL', 9.44, 'soft', '9.44 ms（一半带宽换最低延迟）'], ['LL128', 5.03, 'warm', '5.03 ms'], ['Simple', 4.72, 'seal', '4.72 ms']];
  rows.forEach(([lab, t, g, val], i) => {
    const y = 308 + i * 22;
    body.push(cap(130, y + 11, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(sigBar(140, y, t * 40, 14, `url(#${UID}-${g})`, i * 0.2));
    body.push(cap(140 + t * 40 + 8, y + 11, val, { mono: true, size: 9.5 }));
  });

  body.push(sunkBand(36, 368, 648, '协议交叉 C* = Δlat·BW·η/(1-η) = 1.8 μs × 370.8 GB/s = 667.4 KB → M* ≈ 381.4 KB；C<C* LL 赢、C>C* Simple 赢', { size: 9 }));
  body.push(sealBand(36, 398, 648, '坑：PCIe 平台强开 LL128 → flag 与 data 非原子到达、数据损坏（docs 逐字）；LL128 只在 NVLink 启用，勿绕过门控'));

  return scene(720, 434, body, { label: '三协议 line 布局：LL 16B 四槽 data flag 各半效率 50%，LL128 128B 十五 data 槽加一 flag 槽 93.75%，Simple 512B 无 flag 趋 100%；带宽项 9.44 对 5.03 对 4.72 ms' }).svg();
}

/* ============================================================
 * 8.4 §9（block 3）— device dispatch：编译期特化 + 函数指针表
 * ============================================================ */
function deviceDispatch() {
  const UID = 'g8m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['chip', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 24, 'device dispatch：编译期模板特化 + 函数指针表 —— 运行期零分支，选择成本编译期一次付清', { size: 12, color: 'var(--ink-soft)' }));

  const d1 = node({ id: 'd1', x: 36, y: 48, w: 200, h: 44, role: 'proj', title: 'ncclDevKernel_Generic', sub: 'common.cu L23 · __global__', mono: true, titleSize: 10, subSize: 7.5 });
  const d2 = node({ id: 'd2', x: 280, y: 48, w: 180, h: 44, role: 'op', title: 'ncclKernelMain', sub: 'common.h L420 · SpecializedFnId', mono: true, titleSize: 10.5, subSize: 7.5 });
  const d3 = node({ id: 'd3', x: 504, y: 48, w: 180, h: 44, role: 'data', title: 'RunWorkBatch → RunWorkColl', sub: 'L303 · <Fn,T,RedOp,Algo,Proto>', mono: true, titleSize: 9, subSize: 7.5 });
  nodes.push(d1, d2, d3); body.push(d1.svg, d2.svg, d3.svg);
  [[d1, d2, 0], [d2, d3, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: dl, uid: UID, eid: `k${i}`, arrow: false }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 120, w: 648, h: 140 }));
  body.push(cap(52, 252, 'per (algo × proto) 特化骨架（all_reduce.h · generate.py 实例化）', { size: 9 }));
  const leaves = [
    ['RING + Simple', 'runRing L14 · 两阶段逐 chunk', 'chip', '#cf9d92', 'prev/next 各 1'],
    ['TREE + Simple', 'runTreeSplit L146 · 上下行重叠', 'cool', '#aebcd2', '归约 70% / 广播 30%'],
    ['TREE + LL/LL128', 'runTreeSplit（无 treeUpDown）', 'ok', '#a9bfa9', 'LL 树走 split 重叠'],
    ['NVLS + Simple', 'scatter/gather/reduce-bcast L390', 'warm', '#cbb98d', '归约搬进 NVSwitch'],
  ];
  leaves.forEach(([title, sub, g, stroke, note], i) => {
    const x = 52 + i * 160;
    body.push(gradCard(UID, g, x, 156, 148, 64, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 74}" y="182" text-anchor="middle" font-size="10">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 74}" y="200" text-anchor="middle" font-size="7.5">${sub}</text>`);
    const d = `M 594 92 C 594 124, ${x + 74} 124, ${x + 74} 156`;
    body.push(`<path class="dia-edge" d="${d}"/>`);
    body.push(pathPulse(d, { dur: 1.4, delay: 0.8 + i * 0.3 }));
    body.push(arrowHead(x + 74, 156, 0, 1));
    body.push(cap(x + 74, 236, note, { mono: true, size: 7.5, anchor: 'middle' }));
  });

  body.push(sunkBand(36, 270, 648, '函数指针表 ncclDevFuncTable 按 (coll × redop × type × algo × proto) 索引 —— kernel 数爆炸式特化，按架构/精度裁剪', { size: 9.5, mono: false }));
  body.push(cap(36, 310, 'runTreeSplit：Simple 取 nthreads/2；LL/LL128 取 70% 归约 / 30% 广播 —— 收 3 路归约比发 3 路更耗计算（注释逐字）', { size: 9.5 }));
  body.push(cap(36, 326, '与 CUTLASS manifest 同构（5.2 §9）：组合成本前置编译期，热路径只留一次查表；channel ↔ CTA 一一对应（blockIdx.x）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 334, body, { label: 'device dispatch 链：ncclDevKernel_Generic 经 ncclKernelMain 与 RunWorkColl 按算法协议分到 runRing runTreeSplit NVLS 四骨架，编译期特化运行期查表零分支' }).svg();
}

/* ============================================================
 * 8.4 §7（afterHeading）— cost model：α-β 代码形态 + per-algo 修正
 * ============================================================ */
function costModel() {
  const UID = 'g8u';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 24, 'cost model：α-β 模型的代码形态 —— 理论效率管上界，模型修正管实际', { size: 12, color: 'var(--ink-soft)' }));

  body.push(sunkBand(36, 44, 648, 'time = lat × latCount + nBytes/(1000 × bw)　（tuning_general.cc L58，单位 μs）', { size: 11 }));

  // 单位核对链
  const chip = (x, w, t) => {
    body.push(gradCard(UID, 'mid', x, 92, w, 36, '#c6c0af', 8));
    body.push(cap(x + w / 2, 114, t, { mono: true, size: 9.5, anchor: 'middle' }));
  };
  chip(36, 140, 'nBytes/bw → ns');
  chip(206, 120, '÷1000 → μs');
  chip(356, 150, '与 lat 项同单位相加');
  body.push(`<path class="dia-edge" d="M 176 110 H 206"/>`);
  body.push(arrowHead(206, 110, 1, 0));
  body.push(`<path class="dia-edge" d="M 326 110 H 356"/>`);
  body.push(arrowHead(356, 110, 1, 0));
  body.push(cap(520, 106, '代入 1.75e9 B、370.8 GB/s', { mono: true, size: 8.5 }));
  body.push(cap(520, 122, '= 4719.5 μs ≈ 4.72 ms', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  // per-algo 修正双面板
  body.push(gradCard(UID, 'warm', 36, 150, 316, 140, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="52" y="172" font-size="11">ring.cc</text>`);
  [
    'LL：min(llMaxBw, busBw×0.5) —— 50% 效率的代码体现',
    'LL128：busBw×0.92（注释 120/128，略保守）',
    'general：busBw×nRanks/nSteps（n=8 ×8/14≈0.571）',
    '延迟项：(nSteps−nInterSteps)·intraLat + nInterSteps·interLat',
    'plateau：多节点/Blackwell lat×1.4（≥sm80）或 ×1.9',
    'FP8：ring 且 nRanks>8 → ×1024 排最末（精度损失）',
  ].forEach((t, i) => body.push(cap(52, 192 + i * 18, t, { size: 8.2 })));
  body.push(gradCard(UID, 'cool', 368, 150, 316, 140, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="384" y="172" font-size="11">tree.cc（仅 AllReduce）</text>`);
  [
    'busBw×0.92；LL ×1/3.8',
    'LL128 单节点 ×7/9≈0.778（比理论 93.75% 保守，',
    '含 tree incast 余量）；多节点 ×120/128',
    'general：busBw×0.5 —— 2M 流量 → 算法带宽 = bus 之半',
    '延迟项：2×((ppn−1)·intraLat + log2i(nNodes)·interLat)',
    'treeCorrectionFactor[proto][logSize] 按尺寸修正',
  ].forEach((t, i) => body.push(cap(384, 192 + i * 18, t, { size: 8.2 })));

  body.push(cap(36, 318, '选择：遍历候选取最小 timeUs（tuning.cc L153）；NCCL_ALGO/NCCL_PROTO 强制候选集（cost_model.cc L365-379）', { size: 9.5 }));
  body.push(cap(36, 336, 'LL 调度侧 trafficBytes ×4（enqueue.cc L554）：line 开销 2× 之上再计 2× 保守余量，勿把 LL 任务塞太密', { size: 9.5 }));

  body.push(sealBand(36, 350, 648, '两层数勿混：命题 1 的 η 是 line 布局理论上界（线上最多搬多少）；cost model 修正管这个算法/平台实际拿多少', { h: 40 }));
  body.push(cap(48, 383, '三个临界：C* 667.4 KB（协议间，§6）≠ M* 1.83 MB（算法间，8.3）≠ M_c 5.93 MB（ring 内部，8.1）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 402, body, { label: 'cost model 时间公式 lat 乘 latCount 加 nBytes 除 1000bw，单位 ns 除 1000 得 μs，代入 4719.5 μs；ring.cc LL 0.5 LL128 0.92 plateau 1.4 FP8 1024，tree.cc busBw 0.5 LL128 7/9 log2i 延迟项；取最小 timeUs' }).svg();
}

/* ============================================================
 * 8.4 §8（afterHeading）— NVLS multicast：归约搬进 NVSwitch
 * ============================================================ */
function nvlsMulticast() {
  const UID = 'g8v';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0'], ['chip', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 24, 'NVLS：把归约搬进 NVSwitch —— 每 rank 只发 M，SM 占用下降', { size: 12, color: 'var(--ink-soft)' }));

  // 左：multicast 组建立
  body.push(gradCard(UID, 'cool', 36, 48, 320, 150, '#aebcd2'));
  body.push(`<text class="dia-title" x="52" y="70" font-size="11.5">multicast 组建立</text>`);
  body.push(cap(52, 92, 'ncclNvlsInit（nvls.cc L246）探测硬件支持', { size: 9 }));
  body.push(cap(52, 110, 'cuMulticastCreate（L270）查 MULTICAST_SUPPORTED', { mono: true, size: 8 }));
  body.push(cap(52, 128, 'ncclNvlsSetup（L494）建 multicast 组与缓冲', { size: 9 }));
  body.push(cap(52, 150, '可用：第三代 NVSwitch（NVLink4）+ Hopper 及以后（docs 逐字）', { size: 8.5 }));
  body.push(cap(52, 168, '多节点变体 NVLS_TREE：ncclNvlsTreeConnect（L283）', { mono: true, size: 8 }));
  body.push(cap(52, 186, '日志逐字「NVLS multicast support is %savailable」（L277）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：kernel 四组 warp
  body.push(gradCard(UID, 'warm', 372, 48, 312, 150, '#cbb98d'));
  body.push(`<text class="dia-title" x="388" y="70" font-size="10.5">kernel 四组 warp（all_reduce.h L390）</text>`);
  const groups = [
    [388, 84, 'scatter 组', '只发不收 · 写 multicast 组'],
    [536, 84, 'gather 组', '反向收全和'],
    [388, 126, 'reduce 组', '经 nvls->down 网内归约-广播'],
    [536, 126, 'bcast 组', '广播全和'],
  ];
  groups.forEach(([x, y, t, s]) => {
    body.push(gradCard(UID, 'chip', x, y, 140, 34, '#cf9d92', 6));
    body.push(`<text class="dia-title dia-mono" x="${x + 70}" y="${y + 14}" text-anchor="middle" font-size="9">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 70}" y="${y + 27}" text-anchor="middle" font-size="7">${s}</text>`);
  });
  body.push(cap(388, 176, 'FanAsymmetric<0, NCCL_MAX_NVLS_ARITY>（L421）', { mono: true, size: 7.5 }));
  body.push(cap(388, 190, 'ARITY 32（device.h L192）· 只发不收', { mono: true, size: 7.5 }));

  body.push(cap(36, 222, '归约计算从 SM 移进 NVSwitch（wp 逐字「significantly reduces the load on SMs」）—— 通信 kernel 的 SM 占用下降', { size: 9.5 }));

  // 流量对比
  body.push(cap(36, 246, '流量对比（n=8，M=1 GB）：NVLS 每 rank 发送 M，ring 2(n-1)/n·M，比值 1.75', { size: 10 }));
  body.push(cap(140, 267, 'ring', { mono: true, size: 9, anchor: 'end' }));
  body.push(sigBar(150, 256, 280, 14, `url(#${UID}-soft)`, 0));
  body.push(cap(438, 267, '1.75 GB → 4.72 ms', { mono: true, size: 9 }));
  body.push(cap(140, 289, 'NVLS', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(sigBar(150, 278, 160, 14, `url(#${UID}-seal)`, 0.2));
  body.push(cap(318, 289, '1 GB → 2.70 ms', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(560, 267, 'wp「up to 2x throughput gain」', { size: 8.5 }));
  body.push(cap(560, 283, '的流量侧来源', { size: 8.5 }));

  // CollNet 卡
  body.push(gradCard(UID, 'ok', 36, 316, 648, 48, '#a9bfa9'));
  body.push(`<text class="dia-title" x="52" y="336" font-size="11">CollNet = IB SHARP 的 NCCL 侧链（coll_net.cc）</text>`);
  body.push(`<text class="dia-sub" x="52" y="352" font-size="8.5">把归约搬进 IB 交换机（跨机）</text>`);
  body.push(`<text class="dia-sub" x="668" y="336" text-anchor="end" font-size="9">NVLS（NVLink 域）vs IB SHARP（跨机）</text>`);
  body.push(`<text class="dia-sub" x="668" y="352" text-anchor="end" font-size="8.5">对照与部署归 10.2</text>`);

  body.push(sealBand(36, 376, 648, 'NVLS 不在 ncclTransports[] 表里 —— 网内归约不是点对点搬运，走独立 nvls.cc/multicast.cc 路径（§4）'));

  return scene(720, 414, body, { label: 'NVLS multicast 组经 cuMulticastCreate 建立，kernel 分 scatter gather reduce bcast 四组 warp，归约搬进 NVSwitch；每 rank 发送 M 带宽项 2.70 ms 对 ring 1.75 GB 4.72 ms；CollNet 为 IB SHARP 侧链' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/01-collective-primitives',
    afterHeading: /^## 3\. /,
    title: '八原语消息量：均衡四与 n 解耦（AR 1.75 GB）vs root 四热点',
    svg: primitiveVolume,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/01-collective-primitives',
    replacesBlock: 0,
    title: 'ring vs a2a 流量模式：邻居均匀负载 vs 完全图单跳直达',
    svg: ringVsA2a,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/01-collective-primitives',
    afterHeading: /^## 5\. /,
    title: '延迟主导 vs 带宽主导：临界 M_c = 5.93 MB，训练与 serving 各落一侧',
    svg: regimeBalance,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/01-collective-primitives',
    afterHeading: /^## 6\. /,
    title: '原语是语义、链路是放置：transport 随 communicator 放置变（9× 带宽差）',
    svg: placementMap,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    replacesBlock: 0,
    title: 'ring 两阶段时序：scatter-reduce + all-gather 各 n-1 步 = 2(n-1)/n·M',
    svg: ringTwoPhase,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    replacesBlock: 1,
    title: '下界证明：归约树 + 广播树不相交 → 总流量 ≥ 2(n-1)M，ring 达到下界',
    svg: lowerBoundTrees,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    replacesBlock: 2,
    title: '逻辑环 → 物理拓扑：每跳 = GPU→NVSwitch→GPU（非阻塞任意排列）',
    svg: ringPhysical,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    replacesBlock: 3,
    title: 'chunking 流水：填充期后 n 链路满载；多 ring 带宽项 ÷ k',
    svg: ringPipeline,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    afterHeading: /^## 6\. /,
    title: '星型 root 一步 14 GB vs ring 每 rank 1.75 GB；halving 6 步赢延迟不赢带宽',
    svg: starVsRing,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/02-ring-algorithms',
    afterHeading: /^## 7\. /,
    title: '万卡：带宽项与 n 解耦（1.9998）、延迟项 ≈40 ms；分层 ring 跨域字节压到 M/8',
    svg: hierarchicalRing,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/03-tree-algorithms',
    afterHeading: /^## 2\. /,
    title: 'tree 对数步数 vs ring 线性：12/28 μs → 40/4092 μs → 60/98300 μs',
    svg: treeLatency,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/03-tree-algorithms',
    replacesBlock: 0,
    title: '双二叉树（12-rank mirror）：内部节点互补，每 rank ≤ 3D+D = 2M',
    svg: doubleBinaryTree,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/03-tree-algorithms',
    afterHeading: /^## 4\. /,
    title: 'ring/tree 交叉 M* ≈ 1.83 MB：实测 β_eff 差才有交叉（理想模型无）',
    svg: ringTreeCrossover,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/03-tree-algorithms',
    afterHeading: /^## 5\. /,
    title: 'binomial / k-ary / 分层 tree：k 越大延迟越低、incast 越重',
    svg: karyVariants,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/03-tree-algorithms',
    afterHeading: /^## 6\. /,
    title: 'NCCL 算法选择：每个（算法,协议）算预估时间取最小；小消息 tree/NVLS、大消息 ring/NVLS',
    svg: algoSelect,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    replacesBlock: 0,
    title: 'ncclCommInitRank 全流程：bootstrap + 拓扑/路径/图搜索/transport/devComm',
    svg: ncclInitFlow,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    afterHeading: /^## 4\. /,
    title: 'transport 四件套 + NVLS 独立：p2p/shm/net/collNet 按拓扑选',
    svg: transportArchitecture,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    replacesBlock: 1,
    title: 'proxy 线程：GDR 控制面零拷贝 vs 非 GDR 数据面 D2H（三计数器 8 槽）',
    svg: proxyGdr,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    replacesBlock: 2,
    title: 'LL/LL128/Simple line 布局：50% / 93.75% / →100% 效率换延迟',
    svg: protocolLines,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    afterHeading: /^## 7\. /,
    title: 'cost model：time = lat×latCount + nBytes/(1000×bw)；理论效率与模型修正两层数',
    svg: costModel,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    afterHeading: /^## 8\. /,
    title: 'NVLS multicast：归约搬进 NVSwitch，每 rank 只发 M → 2.70 ms（ring 4.72 ms）',
    svg: nvlsMulticast,
  },
  {
    dim: 'gpu',
    slug: '08-nccl-collectives/04-nccl-implementation',
    replacesBlock: 3,
    title: 'device dispatch：编译期特化 + 函数指针表，运行期零分支',
    svg: deviceDispatch,
  },
];
