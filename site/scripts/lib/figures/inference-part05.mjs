// inference Part 5（05-vllm）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs / inference-part01.mjs
// （渐变卡 + feDropShadow 软阴影 + 左名右值双栏 + 暖→冷 ramp + 朱砂 callout + 缓动脉冲）。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id；pulse delay < 3.5s；sig-bar --i ≤ 2.6。
// 块序号 = 该章第 N 个无语言围栏（0 计）；带语言伪代码围栏不画（管线自动算法面板）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性（类选择器 > 表现属性）——
// 显式传 color 时补 inline style 提权，保证朱砂强调真正生效（不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');

// 手工路径上的脉冲（L 形/回环通道用 path 直写；渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快）；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭；方向 = 脉冲 + 布局 + 箭头三重表达）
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

// 常用渐变组（暖→冷 ramp + 朱砂 + 绿）
const G = {
  warm: ['warm', '#f7edde', '#f0e1c8'],
  mid: ['mid', '#f4f0e3', '#ece4d0'],
  panel: ['panel', '#fbf7ef', '#f4ecdd'],
  cool: ['cool', '#eef1f4', '#e2e7ec'],
  cool2: ['cool2', '#e9edf2', '#d9e1ea'],
  ok: ['ok', '#ecf2ec', '#dfe9df'],
  bad: ['bad', '#f8ebe6', '#f1d8cf'],
  seal: ['seal', '#c4503f', '#a83228'],
};
const defsAll = (UID, extra = []) => gradDefs(UID, [...Object.values(G), ...extra]);

// 设计化 callout（朱砂 wash）与汇总条（paper-sunk）
const sealCallout = (y, lines, h = 26) => {
  const out = [`<rect x="36" y="${y}" width="648" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(48, y + 17 + i * 16, t, { size: 10, color: 'var(--seal-deep)' })));
  return out.join('');
};
const sunkStrip = (y, lines, h = 26) => {
  const out = [`<rect x="36" y="${y}" width="648" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`];
  lines.forEach((t, i) => out.push(cap(48, y + 17 + i * 16, t, { size: 10, weight: i === 0 ? '650' : undefined })));
  return out.join('');
};

// 渐变卡节点（带端口，供 edge 使用）
const mkCard = (body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, mono = false, ts = 11.5, ss = 8, rx = 8 }) => {
  body.push(gradCard(UID, g, x, y, w, h, stroke, rx));
  if (title) body.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${sub ? y + h / 2 - 4 : y + h / 2 + 5}" text-anchor="middle" font-size="${ts}">${esc(title)}</text>`);
  if (sub) body.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="${ss}">${esc(sub)}</text>`);
  const n = { id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] };
  nodes.push(n);
  return n;
};

/* ============================================================
 * 5.1 §1（afterHeading）— CPU 开销与重叠：η_gpu 71% → 1.7×
 * 原文：t_gpu=5 ms（blog）· t_cpu=2 ms（教学）；同步 7 ms → 重叠 5 ms；
 *       V0 三问题逐条对治；blog 1.7×；alpha 限制清单是历史快照
 * ============================================================ */
function cpuOverlap() {
  const UID = 'i5o';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));
  const X = (t) => 150 + t * 52; // 52px/ms

  body.push(cap(36, 26, 'CPU 开销与重叠：同步循环 GPU 占比 5/7 ≈ 71% —— V1 把 CPU 活移出关键路径（教学值 t_cpu=2 ms · t_gpu=5 ms）', { size: 12, color: 'var(--ink-soft)' }));

  // 同步循环行
  body.push(gradCard(UID, 'panel', 36, 44, 648, 64, '#cbb98d'));
  body.push(cap(52, 64, '同步循环：步时 = t_cpu + t_gpu = 7 ms', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<g class="sig-bar" style="--i:0"><rect x="${X(0)}" y="72" width="104" height="18" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.2"><rect x="${X(2)}" y="72" width="260" height="18" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8"/></g>`);
  body.push(cap(X(1), 85, 'CPU 2 ms', { size: 8.5, anchor: 'middle' }));
  body.push(cap(X(4.5), 85, 'GPU 前向 5 ms', { size: 8.5, anchor: 'middle' }));
  body.push(cap(X(7), 104, '7 ms/步', { mono: true, size: 9, anchor: 'middle' }));
  body.push(gradCard(UID, 'bad', 560, 58, 110, 36, '#cf9d92', 8));
  body.push(cap(615, 73, 'η_gpu = 5/7', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(615, 87, '≈ 71%', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(easePulse(`M ${X(0)} 81 H ${X(7)}`, 0.2));

  // 重叠行
  body.push(gradCard(UID, 'panel', 36, 124, 648, 64, '#aebcd2'));
  body.push(cap(52, 144, 'V1 重叠：CPU 段藏进 GPU 前向，步时 = max(2, 5) = 5 ms', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<g class="sig-bar" style="--i:0.4"><rect x="${X(0)}" y="152" width="260" height="16" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.6"><rect x="${X(0)}" y="170" width="104" height="9" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/></g>`);
  body.push(cap(X(2.5), 164, 'GPU 前向 5 ms', { size: 8.5, anchor: 'middle' }));
  body.push(cap(X(1), 178, 'CPU 2 ms（重叠）', { size: 7.5, anchor: 'middle' }));
  body.push(gradCard(UID, 'ok', 560, 138, 110, 36, '#a9bfa9', 8));
  body.push(cap(615, 153, 'η_gpu → 100%', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(615, 167, '理想完全隐藏', { size: 8.5, anchor: 'middle' }));
  body.push(easePulse(`M ${X(0)} 160 H ${X(5)}`, 0.8));

  // V0 → V1 三条对治
  const rows = [
    ['scheduler 与 Worker 0 同进程', '分进程 + worker 缓存状态，每步只传 diff'],
    ['每步重建输入 tensor 与 metadata', 'Persistent Batch：缓存 tensor 只应用增量（Numpy）'],
    ['prefix caching 低命中开销大、默认关', '常数时间驱逐，0% 命中吞吐损失 <1%，默认开启'],
  ];
  rows.forEach(([p, r], i) => {
    const y = 208 + i * 38;
    mkCard(body, nodes, UID, { id: `p${i}`, x: 36, y, w: 220, h: 30, g: 'bad', stroke: '#cf9d92', title: p, ts: 9.5 });
    mkCard(body, nodes, UID, { id: `r${i}`, x: 292, y, w: 392, h: 30, g: 'ok', stroke: '#a9bfa9', title: r, ts: 9.5 });
    body.push(edge(`p${i}`, `r${i}`, { nodes, pulse: true, dur: 1.1, delay: 0.4 + i * 0.3, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(292, y + 15, 1, 0));
  });

  body.push(sunkStrip(326, ['blog 实测：相同 kernel 吞吐至多 1.7×（vs V0，without multi-step scheduling）—— 增益主要来自架构而非 kernel']));
  body.push(sealCallout(360, ['坑：blog 的 alpha 限制清单是历史快照 —— 当前 main 特性全有，V0 已从代码库移除']));

  return scene(720, 398, body, { label: 'CPU 开销与重叠：同步循环 CPU 两毫秒加 GPU 五毫秒共七毫秒，GPU 占比约七成一；V1 让 CPU 段藏进前向，步时降到五毫秒，三条 V0 问题逐条对治，blog 实测吞吐至多一点七倍' }).svg();
}

/* ============================================================
 * 5.1 §2（block 0）— V1 进程架构（tp=2, dp=4，17 进程）
 * ============================================================ */
function processArch() {
  const UID = 'i5a';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'V1 进程架构（tp=2 · dp=4 示意）：4 API + 4 EngineCore + 8 GPU worker + 1 coordinator = 17 进程', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 648, h: 84, label: 'API Server 进程 ×4（默认 = DP 度）— HTTP / tokenize / mm 加载 / detokenize / stream' }));
  const apis = [52, 208, 364, 520].map((x, i) =>
    mkCard(body, nodes, UID, { id: `a${i}`, x, y: 70, w: 136, h: 40, g: 'warm', stroke: '#cbb98d', title: `API server ${i}`, sub: 'AsyncLLM frontend', ts: 11.5, ss: 8 }));

  body.push(cap(182, 142, 'ZMQ + msgpack', { size: 9, anchor: 'middle' }));
  body.push(cap(321, 142, '多对多拓扑', { size: 9, anchor: 'middle' }));
  body.push(cap(520, 142, '任何 API → 任何 core', { size: 9, anchor: 'middle' }));

  body.push(`<rect class="dia-zone dia-zone-ink" x="36" y="176" width="470" height="96" rx="14"/>`);
  const cores = [52, 168, 284, 400].map((x, i) =>
    mkCard(body, nodes, UID, { id: `c${i}`, x, y: 206, w: 104, h: 48, g: 'cool', stroke: '#aebcd2', title: `EngineCore ${i}`, sub: 'v1/engine/core.py', mono: true, ts: 10.5, ss: 7.5 }));
  // 多对多总线：每个 API 挂上总线、每个 core 从总线取（不是逐对直连）
  body.push(`<path class="dia-edge strong" d="M 104 150 H 588"/>`);
  apis.forEach((a) => {
    body.push(`<path class="dia-edge" d="M ${a.bottom[0]} 110 V 150"/>`);
  });
  cores.forEach((c) => {
    body.push(`<path class="dia-edge" d="M ${c.top[0]} 150 V 206"/>`);
    body.push(arrowHead(c.top[0], c.top[1], 0, 1));
  });
  body.push(easePulse('M 120 110 V 150 H 452 V 206', 0.3));
  body.push(easePulse('M 588 110 V 150 H 104 V 206', 1.1));

  const co = mkCard(body, nodes, UID, { id: 'co', x: 520, y: 176, w: 164, h: 96, g: 'ok', stroke: '#a9bfa9', title: 'DP Coordinator ×1', sub: '仅 DP>1 时存在', ts: 12, ss: 8.5 });
  body.push(cap(602, 254, 'rank 间负载均衡', { size: 8.5, anchor: 'middle' }));
  body.push(cap(602, 266, 'MoE 同步步协调', { size: 8.5, anchor: 'middle' }));
  body.push(edge(co, cores[3], { nodes, portFrom: co.left, portTo: cores[3].right, dash: true, arrow: false, uid: UID, eid: 'co' }));

  body.push(cap(185, 304, 'shm 环广播', { size: 9, anchor: 'middle' }));
  body.push(cap(323, 304, '写一份', { size: 9, anchor: 'middle' }));
  body.push(cap(461, 304, '各读指针', { size: 9, anchor: 'middle' }));
  body.push(cap(617, 304, '背压', { size: 9, anchor: 'middle' }));

  body.push(`<rect class="dia-zone dia-zone-ink" x="36" y="312" width="648" height="84" rx="14"/>`);
  const ws = [52, 132, 212, 292, 372, 452, 532, 612].map((x, i) =>
    mkCard(body, nodes, UID, { id: `w${i}`, x, y: 342, w: 72, h: 36, g: 'mid', stroke: '#c6c0af', title: `W${i}`, sub: 'GPU ' + i, mono: true, ts: 11, ss: 7.5, rx: 6 }));
  cores.forEach((c, i) => {
    [0, 1].forEach((k) => {
      const w = ws[i * 2 + k];
      body.push(edge(c, w, { nodes, portFrom: c.bottom, portTo: w.top, pulse: true, dur: 1.4, delay: 0.9 + i * 0.18 + k * 0.09, uid: UID, eid: `b${i}${k}` }));
      body.push(arrowHead(w.top[0], w.top[1], 0, 1));
    });
  });

  body.push(cap(36, 412, 'EngineCore ×4（每 DP rank 1 个）：scheduler + KV 管理 · busy loop；GPU Worker ×8（每 GPU 1 = DP×PP×TP）：Worker → GPUModelRunner → model', { size: 9.5 }));
  body.push(cap(36, 430, '共享内存 MessageQueue 广播（rpc_broadcast_mq）：写者只写一份并推进写指针，各 worker 持自己的读指针按序消费 —— 槽位复用要求读者跟上（背压）', { size: 9.5 }));
  body.push(cap(36, 448, '进程数（式 1）：N_proc = A + d + d·p·t + 1[d>1] —— tp=4 单节点 = 1+1+4 = 6 进程；tp=2 dp=4 = 4+4+8+1 = 17', { mono: true, size: 10 }));
  body.push(cap(36, 466, 'CPU 按进程数配而非 GPU 数：frontend 的 tokenize / detokenize / 媒体加载与 EngineCore 调度都是独立 CPU 消耗（配少了 t_cpu 反涨）', { size: 9.5 }));

  return scene(720, 478, body, { label: 'V1 四类进程：四个 API server 经多对多 ZMQ 连四个 EngineCore，DP coordinator 协商，共享内存环广播到八个 GPU worker，共十七进程' }).svg();
}

/* ============================================================
 * 5.1 §5（afterHeading）— diff 协议控制面字节（命题 1）
 * ============================================================ */
function diffProtocol() {
  const UID = 'i5d';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'diff 协议控制面字节（B=64 decode · T=4096 · b=64）：worker 缓存请求状态，每步只传增量', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 40, 320, 136, '#cbb98d'));
  body.push(cap(52, 62, 'NewRequestData — 全量（只发一次）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 84, 'prompt_token_ids：T_p × 4 B = Θ(T_p)', { mono: true, size: 9.5 }));
  body.push(cap(52, 102, 'block_ids：⌈T_p/b⌉ 个块号', { mono: true, size: 9.5 }));
  body.push(cap(52, 120, 'mm_features · sampling_params · lora_request', { mono: true, size: 9 }));
  body.push(cap(52, 144, 'S_full(T_p) = Θ(T_p) · 抢占恢复也按新请求重发', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 162, '首次调度的请求（scheduled_new_reqs 列表）', { size: 8.5 }));

  body.push(gradCard(UID, 'panel', 372, 40, 312, 136, '#aebcd2'));
  body.push(cap(388, 62, 'CachedRequestData — diff（每步）', { size: 10.5, weight: '650' }));
  body.push(cap(388, 84, 'req_ids（定长标识）· new_block_ids', { mono: true, size: 9.5 }));
  body.push(cap(388, 102, 'num_computed_tokens · num_output_tokens', { mono: true, size: 9 }));
  body.push(cap(388, 120, 'new_token_ids 仅 PP 用 · 非 PP 为空', { mono: true, size: 9 }));
  body.push(cap(388, 144, 's_diff = O(1)：没有字段随上下文 T 增长', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(388, 162, 'decode 每步新块至多 ⌈1/b⌉ = 1 个/组', { size: 8.5 }));

  body.push(cap(36, 196, '命题 1（式 2）：bytes_step ≤ n_new · S_full(T_p) + n_old · s_diff —— 两类请求互斥且穷尽本步调度集合', { mono: true, size: 10 }));

  body.push(cap(52, 240, '全量重发', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0"><rect class="dia-bar dia-bar-soft" x="110" y="228" width="512" height="16" rx="3"/></g>`);
  body.push(cap(366, 222, '64 × 16.35 KiB ≈ 1.02 MiB/步 → ~204 MiB/s 序列化 + 拷贝（CPU 开销）', { size: 9, anchor: 'middle' }));
  body.push(cap(52, 270, 'diff 协议', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0.4"><rect class="dia-bar dia-bar-seal" x="110" y="258" width="1" height="16" rx="0.5"/></g>`);
  body.push(cap(122, 270, '64 × 32 B = 2 KiB/步 → ~0.4 MiB/s —— ≈523× 小，IPC 移出关键路径', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(684, 222, '1.02 MiB', { mono: true, size: 9, anchor: 'end' }));
  body.push(cap(110, 288, '条长 ∝ 字节：523× 差距下 diff 条仅 1 像素（示意下限）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealCallout(300, ['边界反例：被抢占请求恢复时按新请求重发全量（scheduler.py L1606「resumed request is re-sent in full」）—— n_new 须计入恢复者']));
  body.push(cap(36, 342, 'worker 侧 persistent batch：InputBatch 缓存 tensor + RequestState 双向映射 / free_indices 槽复用 —— 每步增量写（Numpy），不整批重建', { size: 9.5 }));
  body.push(cap(36, 360, '范围：只算控制面（调度指令）；KV 与权重常驻 worker 显存不随步传输 —— 数据面流量见 1.2 / 8.1', { size: 9.5 }));

  return scene(720, 374, body, { label: 'diff 协议：新请求发全量、已缓存请求只发 O(1) 增量，六十四条 decode 每步控制面从 1.02 MiB 降到 2 KiB，约五百二十三倍' }).svg();
}

/* ============================================================
 * 5.1 §6（block 1）— 一次请求完整数据流：busy loop 五段（签名）
 * ============================================================ */
function requestFlow() {
  const UID = 'i5b';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, '一次请求的完整数据流：frontend ↔ EngineCore 异步 IPC × busy loop 五段（在线路径）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, mono = false, ts = 11.5, ss = 8) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, mono, ts, ss });
  const http = mk('http', 52, 44, 70, 48, 'warm', '#cbb98d', 'HTTP', 'chat/completions', false, 12, 7.5);
  const al = mk('al', 140, 44, 150, 48, 'cool', '#aebcd2', 'AsyncLLM.add_request', 'L411 · asyncio 流式', true, 10.5);
  const ip = mk('ip', 308, 44, 160, 48, 'cool', '#aebcd2', 'InputProcessor', 'tokenize + mm → EngineCoreRequest', false, 11.5, 7.5);
  [[http, al], [al, ip]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: i * 0.2, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(684, 106, 'n 输出共享 prompt：ParentRequest fork n 子请求（块共享 COW，2.1）', { size: 8.5, anchor: 'end' }));

  const inPath = 'M 388 92 V 112 H 24 V 198 H 52';
  body.push(`<path class="dia-edge strong" d="${inPath}"/>`);
  body.push(pathPulse(inPath, { dur: 2, delay: 0.3 }));
  body.push(arrowHead(52, 198, 1, 0));
  body.push(cap(206, 106, 'ZMQ + msgpack（AsyncMPClient.add_request_async L1374）', { size: 9, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 128, w: 648, h: 150, label: 'EngineCore 进程 · run_busy_loop L1814 — 只做 scheduler + executor；网络 IO 在独立 socket 线程' }));
  const s1 = mk('s1', 52, 166, 100, 64, 'cool2', '#9fb0c6', '① schedule', '定组成 + 分块', false, 12, 8.5);
  const s2 = mk('s2', 168, 166, 124, 64, 'cool', '#aebcd2', '② execute_model', 'non_block=True → Future', true, 10.5, 7.5);
  const s3 = mk('s3', 308, 166, 116, 64, 'ok', '#a9bfa9', '③ grammar bitmask', 'CPU · 自动机检查', false, 10.5, 8);
  const s4 = mk('s4', 440, 166, 108, 64, 'bad', '#cf9d92', '④ sample_tokens', '等前向 → 采样', true, 10.5, 8);
  const s5 = mk('s5', 564, 166, 116, 64, 'cool2', '#9fb0c6', '⑤ update_from_output', '追加 / 判完成 / 释放块', true, 8.5, 7.5);
  [[s1, s2], [s2, s3], [s3, s4], [s4, s5]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1, delay: 0.5 + i * 0.25, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(347, 254, '③ CPU 藏进 ② GPU 前向（式 1）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(102, 264, 'input_queue 消化', { size: 8, anchor: 'middle' }));

  // header 缩短到首条边线（x≈296）之前，长说明移到卡下方空带 —— 边线不再穿字
  body.push(zone({ x: 36, y: 300, w: 648, h: 96, label: 'GPU Worker ×N — 共享内存广播 diff' }));
  const fw = mk('fw', 240, 330, 180, 48, 'cool', '#aebcd2', 'forward', 'TP all-reduce · hidden states 暂存', false, 12, 8);
  const gs = mk('gs', 460, 330, 180, 48, 'bad', '#cf9d92', 'sample_tokens（GPU）', 'grammar mask → token ids', false, 11.5, 8);
  body.push(edge(s2, [300, 330], { nodes, portFrom: s2.bottom, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'x1' }));
  body.push(arrowHead(300, 330, 0, 1));
  body.push(edge([360, 330], [480, 230], { pulse: true, dur: 1.4, delay: 1.7, uid: UID, eid: 'x2' }));
  body.push(arrowHead(480, 230, 0, -1));
  body.push(edge([508, 230], [520, 330], { pulse: true, dur: 1.2, delay: 2.2, uid: UID, eid: 'x3' }));
  body.push(arrowHead(520, 330, 0, 1));
  body.push(edge([580, 330], s5, { nodes, portTo: s5.bottom, pulse: true, dur: 1.2, delay: 2.7, uid: UID, eid: 'x4' }));
  body.push(arrowHead(s5.bottom[0], s5.bottom[1], 0, -1));
  body.push(cap(52, 292, '② shm 广播 diff', { size: 8.5 }));
  body.push(cap(355, 288, 'Future 回 hidden', { size: 8.5, anchor: 'middle' }));
  body.push(cap(460, 288, '④ mask+采样', { size: 8.5, anchor: 'middle' }));
  body.push(cap(640, 288, 'token ids 回', { size: 8.5, anchor: 'middle' }));
  body.push(cap(52, 390, 'SchedulerOutput 每步广播一次 · persistent batch 只应用增量（Numpy），不整批重建', { size: 8.5 }));

  const outPath = 'M 680 198 H 700 V 444 H 670';
  body.push(`<path class="dia-edge strong" d="${outPath}"/>`);
  body.push(pathPulse(outPath, { dur: 2, delay: 3.0 }));
  body.push(arrowHead(670, 444, -1, 0));
  body.push(cap(694, 318, 'Outputs · ZMQ 回', { size: 8, anchor: 'end' }));
  const oq = mk('oq', 560, 420, 110, 48, 'warm', '#cbb98d', 'output_queue', 'socket 线程发 L2305', true, 10, 7.5);
  const op = mk('op2', 380, 420, 150, 48, 'cool', '#aebcd2', 'OutputProcessor', 'L554 · RequestState', true, 10.5, 7.5);
  const dt = mk('dt', 190, 420, 160, 48, 'cool', '#aebcd2', 'IncrementalDetokenizer', '增量 · UTF-8 跨 chunk', false, 10.5, 7.5);
  const yd = mk('yd', 52, 420, 110, 48, 'warm', '#cbb98d', 'yield token', 'generate L740 · SSE', false, 11.5, 7.5);
  [[oq, op], [op, dt], [dt, yd]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.left, portTo: b.right, pulse: true, dur: 1.1, delay: 3.0 + i * 0.15, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(b.right[0], b.right[1], -1, 0));
  });

  body.push(cap(36, 490, '离线 LLM / LLMEngine 只换 frontend + client（SyncMP / Inproc 直调）——busy loop 与五段 step 两条路径完全一致（对称架构）', { size: 9.5 }));
  body.push(cap(36, 506, '没活时阻塞在 input_queue.get；有活但本步没跑前向则 sleep(0.001) 让出 GIL —— KV connector 后台传输不被 busy loop 饿死', { size: 9.5 }));

  return scene(720, 516, body, { label: '请求数据流：HTTP 经 AsyncLLM 与 InputProcessor 走 ZMQ 进 EngineCore，五段 step 中 grammar CPU 与前向重叠，worker 经共享内存收 diff，输出回程增量 detokenize 流式 yield' }).svg();
}

/* ============================================================
 * 5.1 §7（block 2）— vllm/v1 模块地图
 * ============================================================ */
function moduleMap() {
  const UID = 'i5c';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'vllm/v1 模块地图（2026-11-23 main 骨架）：第 1–4 章的机制按层落进这些文件', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 9.5, ss = 8) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, mono: true, ts, ss });

  body.push(zone({ x: 36, y: 40, w: 648, h: 78, label: 'engine/ — frontend + 引擎核心（在线 / 离线两入口同一核心）' }));
  const e1 = mk('e1', 52, 66, 148, 40, 'warm', '#cbb98d', 'async_llm · llm_engine', '两入口：在线 / 离线');
  const e2 = mk('e2', 210, 66, 148, 40, 'cool', '#aebcd2', 'core · core_client', 'busy loop / IPC client');
  const e3 = mk('e3', 368, 66, 148, 40, 'cool', '#aebcd2', 'input/output_processor', 'detokenizer · 分词外置');
  const e4 = mk('e4', 526, 66, 148, 40, 'ok', '#a9bfa9', 'coordinator · tensor_ipc', 'parallel_sampling');
  [[e1, e2, 0], [e2, e3, 0.3]].forEach(([a, b, dl]) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `e${dl}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(edge(e3, e4, { nodes, dash: true, arrow: false, uid: UID, eid: 'e34' }));

  body.push(zone({ x: 36, y: 132, w: 648, h: 78, label: 'core/ — 调度器 + KV 管理（CPU 侧 · 5.2 逐行讲解）' }));
  mk('k1', 52, 158, 148, 40, 'cool2', '#9fb0c6', 'sched/', 'sched · async · queue · output', 9.5, 7.5);
  mk('k2', 210, 158, 148, 40, 'warm', '#cbb98d', 'block_pool · manager', '块池 / KV 管理接口');
  mk('k3', 368, 158, 148, 40, 'warm', '#cbb98d', 'coordinator · single_type', 'Unitary / Hybrid / 逐类型', 9, 7.5);
  mk('k4', 526, 158, 148, 40, 'warm', '#cbb98d', 'utils · planning · builder', 'encoder_cache · hash 链', 9, 7.5);

  body.push(`<rect x="36" y="222" width="648" height="30" rx="10" fill="rgb(168 50 40 / 0.03)" stroke="rgb(168 50 40 / 0.4)" stroke-width="1.1" stroke-dasharray="5 6"/>`);
  body.push(cap(52, 242, 'v1/ 根：kv_cache_interface.py · kv_cache_layout.py — spec 数据类与 stride 布局枚举（不在 core/ 下）', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 266, w: 648, h: 78, label: 'executor/ → worker/ — 执行链（5.3 逐行讲解）' }));
  const x1 = mk('x1', 52, 292, 180, 40, 'cool', '#aebcd2', 'executor/', 'abstract · uniproc · multiproc · ray_v2', 9.5, 7);
  const x2 = mk('x2', 248, 292, 140, 40, 'cool', '#aebcd2', 'gpu_worker.py', '显存预算 / 编译预热');
  const x3 = mk('x3', 404, 292, 270, 40, 'cool', '#aebcd2', 'worker/gpu/', 'model_runner · input_batch · block_table · sample/ · mm/', 9.5, 7.5);
  [[x1, x2, 0.6], [x2, x3, 0.9]].forEach(([a, b, dl]) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `x${dl}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 358, w: 648, h: 76, label: '算子与特性模块（5.3 / 5.4）' }));
  const dcards = [
    [52, 104, 'attention/', 'selector + 实现族'],
    [172, 96, 'sample/', '只剩 ops/'],
    [284, 104, 'spec_decode/', 'metrics · dynamic'],
    [404, 128, 'structured_output/', 'grammar backend'],
    [548, 126, 'kv_offload/', '+ simple_kv_offload/'],
  ];
  dcards.forEach(([x, w, t, s], i) => {
    mk(`d${i}`, x, 384, w, 34, 'mid', '#c6c0af', t, null, 9.5);
    body.push(cap(x + w / 2, 428, s, { size: 7.5, anchor: 'middle' }));
  });

  body.push(cap(36, 452, 'Sampler 在 worker/gpu/sample/sampler.py L42（不在 v1/sample/）· v1/watermarking/ = 生成文本水印 ≠ KV watermark · metrics/ = Prometheus 导出', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 464, body, { label: 'vllm v1 模块分层地图：engine 前端与核心、core 调度与 KV 管理、根目录 spec 与布局、executor 到 worker 执行链、算子与特性模块' }).svg();
}

/* ============================================================
 * 5.2 §2（afterHeading）— 统一 token 视图与预算钳位
 * 原文：num_new_tokens 差值 + 三道钳位；预算 2048 · 64 decode + 8192 prompt
 *       → chunk 1984 · 5 步（1984×4 + 256）；抢占步不准入；乐观推进
 * ============================================================ */
function tokenBudget() {
  const UID = 'i5p';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '统一 token 视图：调度器不贴 phase 标签，只盯差值 —— 三道钳位定下本步工作量', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 48, '#cbb98d'));
  body.push(cap(52, 64, 'num_new_tokens = num_tokens_with_spec + num_output_placeholders − num_computed_tokens', { mono: true, size: 10 }));
  body.push(cap(52, 82, 'prefill = 差值等于 prompt 长 · decode = 差值等于 1 · chunked prefill = 差值分多步还 · 投机 = 差值含 draft', { size: 9 }));

  const clamps = [
    ['① 长 prefill 帽', 'threshold：防一条长 prompt 饿死他人'],
    ['② token 预算', 'token_budget = max_num_scheduled_tokens'],
    ['③ 输入预算扣 draft', 'input_budget − draft_slots'],
  ];
  clamps.forEach(([t, s], i) => {
    mkCard(body, nodes, UID, { id: `c${i}`, x: 36 + i * 216, y: 108, w: 200, h: 56, g: 'cool', stroke: '#aebcd2', title: t, sub: s, ts: 11, ss: 7.5 });
  });
  body.push(cap(36, 184, '随后还有 max_model_len 钳位与 Mamba 块对齐；adaptive 帽保证公平份额 max(threshold, 预算 ÷ 请求数)', { size: 9 }));

  // 算例：预算 2048 = 64 decode + 1984 新请求 —— 两行统一 px/token，1984 条跨行等长
  body.push(gradCard(UID, 'panel', 36, 200, 648, 110, '#aebcd2'));
  body.push(cap(52, 220, '代入本章设定：预算 2048 · 批内 64 条 decode（各差 1 token）· 一条 8192 prompt 新请求', { size: 9.5, color: 'var(--ink-faint)' }));
  const PXT = 480 / 8192; // px/token，上下两行同一比例（480px = 8192 token）
  body.push(`<g class="sig-bar" style="--i:0"><rect x="52" y="232" width="${(64 * PXT).toFixed(2)}" height="18" rx="1.5" fill="url(#${UID}-cool2)" stroke="#9fb0c6" stroke-width="0.8"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.2"><rect x="${(55 + 64 * PXT).toFixed(2)}" y="232" width="${(1984 * PXT).toFixed(2)}" height="18" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/></g>`);
  body.push(cap(60, 228, '64 decode', { size: 8, anchor: 'middle' }));
  body.push(cap(185, 245, '1984 给新请求 = min(8192, 2048−64)，本步共 2048', { size: 9 }));
  body.push(cap(52, 262, '两行同比例（480 px = 8192 token）：上行 1984 条与下行「步1」条等长', { size: 7.5, color: 'var(--ink-faint)' }));
  // chunk 进程：1984×4 + 256 = 8192，5 步
  const cw = 1984 * PXT;
  for (let i = 0; i < 5; i++) {
    const w = i < 4 ? cw : 256 / 8192 * 480;
    const x = 52 + i * (cw + 3);
    body.push(`<g class="sig-bar" style="--i:${(0.4 + i * 0.2).toFixed(1)}"><rect x="${x.toFixed(1)}" y="268" width="${w.toFixed(1)}" height="14" rx="3" fill="${i < 4 ? `url(#${UID}-mid)` : `url(#${UID}-bad)`}" stroke="${i < 4 ? '#c6c0af' : '#cf9d92'}" stroke-width="0.8"/></g>`);
    body.push(cap(x + w / 2, 296, `步${i + 1}`, { size: 8, anchor: 'middle' }));
  }
  body.push(cap(560, 280, '8192 prompt 共 5 步', { size: 9 }));
  body.push(cap(560, 296, '1984×4 + 256', { mono: true, size: 8.5 }));

  body.push(sunkStrip(330, ['本步发生过抢占就不准入新请求（L1041）—— 防刚腾出的块立刻被新请求吃掉']));
  body.push(cap(36, 372, '调度收尾乐观推进计数器：下一 chunk 不必等本步输出回来就能排 —— async 流水的计数基础（§8）', { size: 9.5 }));

  return scene(720, 388, body, { label: '统一 token 视图：本步 token 数等于总 token 减已算前缀，经长 prefill 帽、token 预算、输入预算扣 draft 三道钳位；预算两千零四十八先扣六十四条 decode，新请求分到一千九百八十四，八千一百九十二的 prompt 五步算完' }).svg();
}

/* ============================================================
 * 5.2 §4（afterHeading）— 抢占 recompute-only 与恢复成本
 * 原文：allocate_slots None → victim → 释放清零 → 回 waiting；
 *       恢复 133 ms → 命中 34.9 ms（T=4096 · δ=3072）；deque/heap prepend；
 *       stale output 返回不改计数器；watermark 准入预留
 * ============================================================ */
function preemptRecompute() {
  const UID = 'i5q';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'V1 抢占 = recompute-only：释放块、进度清零、回 waiting —— 没有 swap 路径', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['allocate_slots 返回 None', 'running 段重试循环 L898'],
    ['选 victim', 'FCFS 最晚到 · PRIORITY 最低优先级'],
    ['释放块 + 进度清零', 'num_computed_tokens = 0 · PREEMPTED'],
    ['回 waiting', 'FCFS 队头 · PRIORITY 按序'],
  ];
  const xs = [36, 210, 384, 558];
  const ws = [150, 150, 150, 126];
  const scards = steps.map(([t, s], i) =>
    mkCard(body, nodes, UID, { id: `s${i}`, x: xs[i], y: 48, w: ws[i], h: 48, g: i === 2 ? 'bad' : 'cool', stroke: i === 2 ? '#cf9d92' : '#aebcd2', title: t, sub: s, ts: 10, ss: 7 }));
  scards.forEach((c, i) => {
    if (i < 3) {
      body.push(edge(c, scards[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `p${i}` }));
      body.push(arrowHead(xs[i + 1], 72, 1, 0));
    }
  });

  const rec = mkCard(body, nodes, UID, { id: 'rec', x: 36, y: 124, w: 300, h: 56, g: 'ok', stroke: '#a9bfa9', title: '恢复 = 重算 prefill（不是 swap 回来）', sub: '释放块带 hash 仍是驱逐候选：命中前缀免算', ts: 10.5, ss: 8 });
  const recPath = 'M 621 96 V 108 H 186 V 124';
  body.push(`<path class="dia-edge strong" d="${recPath}"/>`);
  body.push(pathPulse(recPath, { dur: 1.6, delay: 1.0 }));
  body.push(arrowHead(rec.top[0], rec.top[1], 0, 1));

  // 恢复成本条（1.8px/ms）
  body.push(gradCard(UID, 'panel', 360, 112, 324, 100, '#cbb98d'));
  body.push(cap(376, 132, '恢复成本（T=4096 · 命中 δ=3072 = 75%）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(376, 152, '全量 recompute', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0.3"><rect class="dia-bar dia-bar-soft" x="470" y="142" width="199" height="13" rx="3"/></g>`);
  body.push(cap(665, 152, '133 ms', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(376, 176, '命中前缀恢复', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0.6"><rect class="dia-bar dia-bar-seal" x="470" y="166" width="52" height="13" rx="3"/></g>`);
  body.push(cap(530, 176, '34.9 ms', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(376, 200, 'prefix cache 把恢复成本压到约 1/4（133 − 98.1）', { size: 9, color: 'var(--seal-deep)' }));

  // 队列语义
  body.push(gradCard(UID, 'panel', 36, 232, 648, 76, '#aebcd2'));
  body.push(cap(52, 252, '恢复去向随策略异：同一个 prepend_request 接口，两种队列语义', { size: 9.5, color: 'var(--ink-faint)' }));
  mkCard(body, nodes, UID, { id: 'dq', x: 52, y: 262, w: 300, h: 34, g: 'warm', stroke: '#cbb98d', title: 'FCFS = deque：prepend 插队头', sub: '被抢请求下一步优先恢复', ts: 10, ss: 7.5 });
  mkCard(body, nodes, UID, { id: 'hp', x: 368, y: 262, w: 300, h: 34, g: 'cool', stroke: '#aebcd2', title: 'PRIORITY = heap：prepend 按序重插', sub: '低优先级者可能继续排后面', ts: 10, ss: 7.5 });

  body.push(cap(36, 330, 'async 在途输出标 stale：照常返回（丢掉会扰动投机接受率）但不改已清零的计数器，update_from_output 逐步 drain', { size: 9.5 }));
  body.push(sealCallout(348, ['watermark 是准入预留不是抢占触发器：只约束 WAITING/PREEMPTED 且本步已有调度；默认 0.0']));
  body.push(cap(36, 392, 'full_sequence_must_fit：准入前查全输入序列装得下（prompt + 已生成，不含未来生成）—— 防 chunked prefill 过度准入', { size: 9.5 }));

  return scene(720, 408, body, { label: '抢占流程：分配返回 None 后选 victim 释放块进度清零回 waiting，恢复走重算；全量一百三十三毫秒，命中前缀后三十四点九毫秒；FCFS 插队头 PRIORITY 按序重插' }).svg();
}

/* ============================================================
 * 5.2 §5（block 0）— KV 管理三层架构
 * ============================================================ */
function kvThreeLayer() {
  const UID = 'i5e';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'KV 管理三层：调度器接口 → 跨组协调 → 逐类型块逻辑（全组共享一个 BlockPool）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 12, ss = 8) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, ts, ss });
  const sch = mk('sch', 250, 44, 220, 44, 'cool2', '#9fb0c6', 'Scheduler', 'schedule() 只看到 KVCacheManager', 12.5, 8.5);
  const mgr = mk('mgr', 250, 116, 220, 56, 'cool', '#aebcd2', 'KVCacheManager（L130）', 'get_computed_blocks / allocate_slots / free / cache_blocks', 11.5, 7);
  const co = mk('co', 250, 200, 220, 56, 'ok', '#a9bfa9', 'KVCacheCoordinator（L84）', 'Unitary / Hybrid / NoPrefixCache · LCM 调度粒度', 11.5, 7.5);
  [[sch, mgr, 0], [mgr, co, 0.4]].forEach(([a, b, dl]) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `v${dl}` }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });
  body.push(cap(482, 140, '接口层：命中查找 / 分配 / 释放 / 写缓存', { size: 8.5 }));
  body.push(cap(482, 224, '协调层：scheduler_block_size = 各组块大小公倍数', { size: 8.5 }));
  body.push(cap(482, 238, '（chunk 与命中边界同时落在每组块边界上）', { size: 8.5 }));

  const bp = mk('bp', 52, 296, 280, 64, 'warm', '#cbb98d', 'BlockPool（L107）×1 全组共享', 'free_block_queue + cached_block_hash_to_block + null_block', 11.5, 7);
  const st = mk('st', 372, 296, 312, 64, 'bad', '#cf9d92', 'SingleTypeKVCacheManager × 组数', 'FullAttentionManager / SlidingWindowManager / MambaManager …', 11.5, 7.5);
  body.push(edge(co, bp, { nodes, portFrom: co.bottom, portTo: bp.top, pulse: true, dur: 1.4, delay: 0.9, uid: UID, eid: 'b1' }));
  body.push(arrowHead(bp.top[0], bp.top[1], 0, 1));
  body.push(edge(co, st, { nodes, portFrom: co.bottom, portTo: st.top, pulse: true, dur: 1.4, delay: 1.1, uid: UID, eid: 'b2' }));
  body.push(arrowHead(st.top[0], st.top[1], 0, 1));

  body.push(cap(36, 384, 'FreeKVCacheBlockQueue = 零分配双向链表：O(1) 中部摘除（块自带 prev/next 指针）、全程不新建 Python 对象 → 0% 命中吞吐损失 <1%', { size: 9.5 }));
  body.push(cap(36, 400, 'free_blocks：无 hash 块 prepend 队头（LIFO 立即复用）· 有 hash 块 append 队尾（FIFO / LRU 驱逐）；free 逆序释放保前缀链', { size: 9.5 }));
  body.push(cap(36, 416, 'page = bκ：GQA 256 KiB/层/块 vs MLA 64 KiB（V4.1，单 latent d_V=0）—— hybrid 单池统一 page size 靠调 block_size 或 pad 对齐（§7）', { size: 9.5 }));

  return scene(720, 428, body, { label: 'KV 三层架构：调度器经 KVCacheManager 接口到协调器，协调器分叉到全组共享的块池与逐类型管理器，自由队列零分配链表支撑常数时间驱逐' }).svg();
}

/* ============================================================
 * 5.2 §6（afterHeading）— hybrid 命中不动点（签名）
 * ============================================================ */
function hybridFixedPoint() {
  const UID = 'i5f';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));
  const P = 9.5, X0 = 52; // 64 块 · cell 8.5 + gap 1

  body.push(cap(36, 24, 'hybrid 命中不动点（教学 full+SWA · b=64 · w=128 · T=4096）：full 命中 3072，SWA 缩长到 2944', { size: 12, color: 'var(--ink-soft)' }));

  const strip = (y, state) => {
    for (let i = 0; i < 64; i++) {
      const x = X0 + i * P;
      const s = state(i);
      if (s === 'cached') {
        body.push(`<g class="sig-cell" style="--i:${(i * 0.02).toFixed(2)}"><rect x="${x}" y="${y}" width="8.5" height="20" rx="2" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9"/></g>`);
      } else if (s === 'evicted') {
        body.push(`<rect x="${x}" y="${y}" width="8.5" height="20" rx="2" fill="none" stroke="var(--seal)" stroke-width="0.9" stroke-dasharray="2 2"/>`);
      } else {
        body.push(`<rect x="${x}" y="${y}" width="8.5" height="20" rx="2" fill="none" stroke="var(--rule)" stroke-width="0.9" stroke-dasharray="2 3"/>`);
      }
    }
  };

  body.push(cap(52, 56, 'full 组：左→右扫，第一个 miss 即停（链式 hash：前块 miss 则后块必 miss）—— 块 0–47 cached', { size: 9.5 }));
  strip(66, (i) => (i < 48 ? 'cached' : 'miss'));
  body.push(`<line x1="${X0 + 48 * P}" y1="60" x2="${X0 + 48 * P}" y2="92" stroke="var(--ink-faint)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(cap(X0 + 48 * P, 60, '3072', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<line x1="${X0 + 46 * P}" y1="60" x2="${X0 + 46 * P}" y2="92" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
  body.push(`<rect x="${X0 + 46 * P}" y="66" width="18" height="20" rx="2" fill="none" stroke="var(--seal-deep)" stroke-width="1.1" stroke-dasharray="2 2"/>`);
  body.push(cap(X0 + 46 * P, 104, '2944（最终）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 104, '0', { mono: true, size: 8.5 }));
  body.push(cap(660, 104, '4096', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(cap(280, 118, 'full 向下封闭：截断到 2944 后块 0–45 ⊆ cached，仍覆盖该前缀', { size: 8.5, anchor: 'middle' }));

  body.push(cap(52, 140, 'SWA 组：右→左扫，找最右连续 cached 段 ≥ ⌈(w−1)/b⌉ = 2 块 —— 块 46/47 已驱逐（虚线）、44/45 cached', { size: 9.5 }));
  strip(150, (i) => (i === 44 || i === 45 ? 'cached' : i === 46 || i === 47 ? 'evicted' : 'null'));
  const scan = `M 656 180 H ${X0 + 44 * P + 4}`;
  body.push(`<path class="dia-edge strong" d="${scan}"/>`);
  body.push(pathPulse(scan, { dur: 1.8, delay: 1.0 }));
  body.push(arrowHead(X0 + 44 * P + 4, 180, -1, 0));
  body.push(cap(560, 194, '段右边界 = 命中终点：46 × 64 = 2944 < 3072 → 触发缩长', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 194, '窗外块 = null_block 占位', { size: 8.5 }));

  const mk = (id, x, w, g, stroke, title, sub) =>
    mkCard(body, nodes, UID, { id, x, y: 216, w, h: 48, g, stroke, title, sub, ts: 11, ss: 8 });
  const f1 = mk('f1', 52, 150, 'cool', '#aebcd2', '候选 ℓ = 3072', 'full 组先查给上界');
  const f2 = mk('f2', 232, 170, 'bad', '#cf9d92', 'SWA 重查 → 2944', '缩长：46/47 不在缓存');
  const f3 = mk('f3', 432, 150, 'ok', '#a9bfa9', 'full 截断到 2944', '向下封闭 · 不必重查');
  const f4 = mk('f4', 612, 72, 'warm', '#cbb98d', '收敛 ✓', '各组同前缀');
  [[f1, f2, 0.4], [f2, f3, 1.2], [f3, f4, 2.0]].forEach(([a, b, dl]) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `p${dl}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(360, 286, '通用不动点算法两轮；is_simple_hybrid（恰 full+X 两组、full 在前）一轮 break + 收尾截断 —— 代码实际路径', { size: 9, anchor: 'middle' }));

  body.push(cap(36, 314, '命题 1：hit_length 单调减整数列 → 至多 ⌊ℓ₀/a⌋+2 轮终止（ℓ₀ = num_tokens−1 一般不对齐，首轮缩量可 < a）；退出时无组再缩 → 各组覆盖同一前缀', { size: 9.5 }));
  body.push(cap(36, 332, 'MLA 组：page = 64 × 1024 = 64 KiB/层/块（V4.1，d_V=0 单 latent）vs GQA 256 KiB —— 协调器视其为又一个组，无特殊分支（式 1）', { size: 9.5 }));
  body.push(cap(36, 350, 'SWA 驻留帽 = ⌈(w−1+r+f)/b⌉+1（r = extra retained · f = in-flight）；稳态 w=128 · b=64 → 3 块；remove_skipped_blocks 逐 chunk 释放窗外块', { size: 9.5 }));

  return scene(720, 364, body, { label: 'hybrid 不动点：full 组左到右命中三千零七十二，SWA 组右到左只接受二千九百四十四，full 向下封闭截断后各组覆盖同一前缀收敛' }).svg();
}

/* ============================================================
 * 5.2 §7（afterHeading）— 容量规划：profile → num_blocks
 * 原文：48 GiB / 8 MiB = 6144 块 · 384K token · 满窗并发 3；
 *       多 worker 取 min；图内存与 KV 互斥
 * ============================================================ */
function capacityPlan() {
  const UID = 'i5r';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '从显存测量到块数：一条规划链把 profile 结果变成 num_blocks', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    ['profile_run', 'dummy 前向测峰值激活（model_runner L1100）'],
    ['determine_available_memory', '算出可用于 KV 的字节（gpu_worker L724）'],
    ['get_kv_cache_configs', '汇总各 worker 产出 KVCacheConfig（L1456）'],
  ];
  const ccards = chain.map(([t, s], i) =>
    mkCard(body, nodes, UID, { id: `c${i}`, x: 36 + i * 216, y: 48, w: 200, h: 56, g: 'cool', stroke: '#aebcd2', title: t, sub: s, mono: true, ts: 9.5, ss: 7.5 }));
  ccards.forEach((c, i) => {
    if (i < 2) {
      body.push(edge(c, ccards[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `k${i}` }));
      body.push(arrowHead(36 + (i + 1) * 216, 76, 1, 0));
    }
  });

  body.push(sunkStrip(124, ['num_blocks = ⌊M_avail / (b Σκ)⌋ = ⌊48 GiB / 8 MiB⌋ = 6144（分母 = 64 × 32 层 × 4096 B = 一个块全层字节）']));

  const chips = [
    ['6144 块 × 64 = 384K token', 'KV 池总容量（2.1 §4 同池）'],
    ['131072 长请求 = 2048 块', 'max_model_len 单请求 ⌈131072/64⌉'],
    ['满窗并发 = 3 条', '⌊6144/2048⌋（9.1 容量规划入口）'],
  ];
  chips.forEach(([t, s], i) => {
    mkCard(body, nodes, UID, { id: `n${i}`, x: 36 + i * 216, y: 168, w: 200, h: 56, g: i === 2 ? 'warm' : 'mid', stroke: i === 2 ? '#cbb98d' : '#c6c0af', title: t, sub: s, ts: 10.5, ss: 7.5 });
  });

  body.push(cap(36, 252, '多 worker 取 min num_blocks 并按比例缩 tensor —— PP 各 stage 层数/显存不同，取最紧者，块号在所有 worker 一致', { size: 9.5 }));
  body.push(cap(36, 270, 'hybrid 单池只容一种 page size：不同 κ 的层调 block_size 或 pad 对齐（Gemma-3-27b：52 SWA + 10 full → 1 full 组 + 6 SWA 组）', { size: 9.5 }));
  body.push(sealCallout(288, ['图内存池与 KV 容量互斥：CUDA Graph 的内存须在规划里预留（5.3 §6）']));
  body.push(cap(36, 330, 'check_enough_kv_cache_memory：可用显存至少装得下一条 max_model_len 请求，不够报错并给 hint；estimate_max_model_len 二分搜最大模型长', { size: 9.5 }));

  return scene(720, 346, body, { label: '容量规划链：profile 测峰值激活、算可用显存、汇总产配置；四十八 GiB 除以每块八 MiB 得六千一百四十四块，合三十八万四千 token，十三万一千零七十二长的请求满窗并发三条' }).svg();
}

/* ============================================================
 * 5.2 §8（afterHeading）— async placeholder 重叠
 * 原文：GPU 跑 N 时 CPU 排 N+1；placeholder 计数占位；
 *       同步 7 ms → async 5 ms（1.4×）；正确性三要件
 * ============================================================ */
function asyncPlaceholder() {
  const UID = 'i5s';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));
  const X = (t) => 150 + t * 44; // 44px/ms

  body.push(cap(36, 26, 'Async 调度：GPU 跑第 N 步时 CPU 排第 N+1 步 —— placeholder 是计数占位，不是真实 token', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 110, '#aebcd2'));
  body.push(cap(52, 64, '步时轴（教学值 t_cpu=2 ms · t_gpu=5 ms）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 88, 'GPU', { size: 9.5, weight: '650' }));
  body.push(cap(52, 122, 'CPU', { size: 9.5, weight: '650' }));
  body.push(`<g class="sig-bar" style="--i:0"><rect x="${X(0)}" y="76" width="220" height="18" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.3"><rect x="${X(5)}" y="76" width="220" height="18" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.8"/></g>`);
  body.push(cap(X(3.5), 89, 'forward N', { size: 8.5, anchor: 'middle' }));
  body.push(cap(X(7.5), 89, 'forward N+1', { size: 8.5, anchor: 'middle' }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect x="${X(0)}" y="110" width="88" height="18" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.8"><rect x="${X(5)}" y="110" width="88" height="18" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.8"/></g>`);
  body.push(cap(X(1), 123, '排 N+1', { size: 8, anchor: 'middle' }));
  body.push(cap(X(6), 123, '排 N+2', { size: 8, anchor: 'middle' }));
  body.push(`<line x1="${X(0)}" y1="70" x2="${X(0)}" y2="134" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(`<line x1="${X(2)}" y1="70" x2="${X(2)}" y2="134" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(cap(X(1), 146, 'CPU 段藏进 GPU 前向', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(620, 89, 'placeholder', { mono: true, size: 8.5 }));
  body.push(cap(620, 103, '[-1]×n 占位', { mono: true, size: 8.5 }));
  body.push(cap(620, 122, '真实 id 由 worker', { size: 8 }));
  body.push(cap(620, 134, '产出后回填', { size: 8 }));
  body.push(easePulse(`M ${X(0)} 85 H ${X(10)}`, 0.4));

  // 步时对比（36px/ms）
  body.push(cap(52, 186, '同步', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0.2"><rect class="dia-bar dia-bar-soft" x="110" y="176" width="252" height="14" rx="3"/></g>`);
  body.push(cap(370, 187, '7 ms/步', { mono: true, size: 9 }));
  body.push(cap(52, 212, 'async', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect class="dia-bar dia-bar-seal" x="110" y="202" width="180" height="14" rx="3"/></g>`);
  body.push(cap(298, 213, '理想 5 ms/步（1.4×）—— GPU 占比 71% → 100%（5.1 式 1）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sunkStrip(240, ['正确性要件：placeholder 计数 + 乐观推进（§2）+ stale output drain（§4）']));
  body.push(cap(36, 282, 'SGLang 用 FutureMap 中继真实 token 值，形态不同；完整 bubble 计算与 resolve 证明见 6.2', { size: 9.5 }));
  body.push(cap(36, 300, '官方 doc 逐字：while the GPU executes step N, the CPU schedules step N+1, using placeholders for the tokens that step N will produce.', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 316, body, { label: 'async 调度时序：GPU 前向五毫秒期间 CPU 用两毫秒排下一步，placeholder 计数占位真实 id 回填；同步七毫秒每步降到理想五毫秒，一点四倍' }).svg();
}

/* ============================================================
 * 5.3 §1（block 0）— 执行链：executor → worker → runner
 * ============================================================ */
function execChain() {
  const UID = 'i5g';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'vLLM 执行链（tp=4 · dp=1 · pp=1，6 进程）：executor 广播 → worker 环境 → runner 单步', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 11.5, ss = 8) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, ts, ss });
  const api = mk('api', 52, 44, 140, 44, 'warm', '#cbb98d', 'API server 进程', 'frontend（5.1）');
  const core = mk('core', 250, 44, 200, 44, 'cool2', '#9fb0c6', 'EngineCore 进程', 'Scheduler.schedule()（5.2）');
  body.push(edge(api, core, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'ac' }));
  body.push(arrowHead(core.left[0], core.left[1], 1, 0));
  body.push(cap(221, 38, 'ZMQ + msgpack', { size: 8.5, anchor: 'middle' }));

  const ex = mk('ex', 250, 128, 200, 48, 'cool', '#aebcd2', 'MultiprocExecutor L150', 'collective_rpc · 只让 output_rank 回结果', 11, 7.5);
  body.push(edge(core, ex, { nodes, portFrom: core.bottom, portTo: ex.top, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'ce' }));
  body.push(arrowHead(ex.top[0], ex.top[1], 0, 1));
  body.push(cap(362, 112, 'SchedulerOutput（每步 diff，5.1 命题 1）', { size: 9 }));

  // shm 环总线：写一份 → 各 worker 读指针
  body.push(`<path class="dia-edge strong" d="M 350 176 V 200"/>`);
  body.push(`<path class="dia-edge strong" d="M 122 200 H 590"/>`);
  body.push(pathPulse('M 350 176 V 200 H 590', { dur: 1.8, delay: 0.6 }));
  body.push(pathPulse('M 350 200 H 122', { dur: 1.8, delay: 0.6 }));
  body.push(cap(340, 192, 'MessageQueue（shm 环 L498）：写者只写一份', { size: 8.5, anchor: 'end' }));
  body.push(cap(362, 192, '各 worker 持自己的读指针按序消费 · 背压', { size: 8.5 }));

  body.push(zone({ x: 36, y: 224, w: 648, h: 96, label: '' }));
  body.push(cap(200, 232, '单卡环境', { size: 8.5, anchor: 'middle' }));
  body.push(cap(356, 232, '显存预算', { size: 8.5, anchor: 'middle' }));
  body.push(cap(512, 232, '编译预热', { size: 8.5, anchor: 'middle' }));
  body.push(cap(637, 232, 'Worker L233', { size: 8.5, anchor: 'middle' }));
  const ws = [52, 208, 364, 520].map((x, i) => mk(`w${i}`, x, 254, 140, 48, 'mid', '#c6c0af', `Worker ${i}`, 'GPUModelRunner L209', 11.5, 8));
  ws.forEach((w, i) => {
    const bx = 122 + i * 156;
    body.push(edge([bx, 200], w, { nodes, portTo: w.top, pulse: true, dur: 1.2, delay: 0.9 + i * 0.15, uid: UID, eid: `bw${i}` }));
    body.push(arrowHead(w.top[0], w.top[1], 0, 1));
  });

  const em = mk('em', 52, 364, 340, 48, 'bad', '#cf9d92', 'execute_model L1865', 'forward（TP 组内 all-reduce，§3）· hidden states 暂存', 11.5, 8);
  const st = mk('st', 430, 364, 254, 48, 'ok', '#a9bfa9', 'sample_tokens L2279', '采样链（5.4 §7）· 动态分支留图外', 11.5, 8);
  ws.forEach((w, i) => {
    body.push(edge(w, [120 + i * 60, 364], { nodes, portFrom: w.bottom, pulse: true, dur: 1.3, delay: 1.5 + i * 0.15, uid: UID, eid: `we${i}` }));
    body.push(arrowHead(120 + i * 60, 364, 0, 1));
  });
  body.push(edge(em, st, { nodes, pulse: true, dur: 1.2, delay: 2.2, uid: UID, eid: 'es' }));
  body.push(arrowHead(st.left[0], st.left[1], 1, 0));
  body.push(cap(400, 352, 'GPUModelRunner L209 — 两方法分离 = async scheduling 接口前提', { size: 9 }));

  const ret = 'M 684 388 H 704 V 66 H 450';
  body.push(`<path class="dia-edge strong" d="${ret}"/>`);
  body.push(pathPulse(ret, { dur: 2.2, delay: 2.6 }));
  body.push(arrowHead(450, 66, -1, 0));
  body.push(cap(694, 332, '输出回 EngineCore → update_from_output（5.2）', { size: 8.5, anchor: 'end' }));

  body.push(cap(36, 432, '两条 IPC 通道不混：frontend ↔ core 走 ZMQ + msgpack（请求级）；executor ↔ worker 走 shm 环（每步高频小消息，省协议栈与一次拷贝）', { size: 9.5 }));
  body.push(cap(36, 448, 'RayExecutorV2 L239 继承 MultiprocExecutor（跨节点）；旧 ray_distributed_executor.py 已不存在', { size: 9.5 }));
  body.push(cap(36, 464, 'worker：init L1914 · load L637 · avail L724 · warmup L1068；executor 四名 abstract / uniproc / multiproc / ray_v2', { size: 9 }));

  return scene(720, 476, body, { label: '执行链三层：EngineCore 调度输出经 MultiprocExecutor 共享内存环广播四个 worker，GPUModelRunner 的 execute 与 sample 两方法分离，输出回 EngineCore 更新' }).svg();
}

/* ============================================================
 * 5.3 §5（block 1）— attention 调用链：能力筛选 → builder / impl
 * ============================================================ */
function attnCallChain() {
  const UID = 'i5h';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'attention 调用链（引擎调用级）：选择 = 能力约束下的可行性筛选，不是 benchmark 排序（算法级见 3.1）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 11.5, ss = 8) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, ts, ss });
  const n0 = mk('n0', 216, 48, 330, 44, 'warm', '#cbb98d', 'config + KV spec kind（5.2）', 'get_attn_spec_kind L70', 11.5, 8);
  const n1 = mk('n1', 216, 106, 330, 44, 'cool2', '#9fb0c6', 'selector.get_attn_backend L111', '_cached_get_attn_backend L212 · 每模型一次', 11.5, 8);
  body.push(edge(n0, n1, { nodes, portFrom: n0.bottom, portTo: n1.top, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'c0' }));
  body.push(arrowHead(n1.top[0], n1.top[1], 0, 1));

  body.push(cap(360, 160, '六项能力约束先过滤（AttentionBackend L57）→ validate_configuration L296 组合合法性兜底', { size: 9, anchor: 'middle' }));
  const filters = ['head_size', 'kv_dtype', 'block_size', 'CG 模式', 'batch_invariant', 'hisparse'];
  filters.forEach((t, i) => {
    const n = node({ id: `fl${i}`, x: 52 + i * 104, y: 170, w: 96, h: 28, role: 'plain', title: t, mono: true, titleSize: 8.5 });
    nodes.push(n); body.push(n.svg);
  });

  const n2 = mk('n2', 216, 216, 330, 44, 'cool', '#aebcd2', 'AttentionBackend（可行集按平台与偏好定一个）', null, 11);
  body.push(edge([360, 198], n2, { nodes, portTo: n2.top, pulse: true, dur: 1.1, delay: 0.5, uid: UID, eid: 'c1' }));
  body.push(arrowHead(n2.top[0], n2.top[1], 0, 1));

  const bd = mk('bd', 52, 280, 300, 56, 'ok', '#a9bfa9', 'get_builder_cls → builder', 'SchedulerOutput → AttentionMetadata（block_table / seq_lens / slot_mapping）', 11, 7);
  const im = mk('im', 384, 280, 300, 56, 'bad', '#cf9d92', 'get_impl_cls → Impl.forward', 'hidden_states + metadata + kv_cache → 调 3.1 算子算法', 11, 7.5);
  body.push(edge(n2, bd, { nodes, portFrom: n2.bottom, portTo: bd.top, pulse: true, dur: 1.3, delay: 0.9, uid: UID, eid: 'c2' }));
  body.push(arrowHead(bd.top[0], bd.top[1], 0, 1));
  body.push(edge(n2, im, { nodes, portFrom: n2.bottom, portTo: im.top, pulse: true, dur: 1.3, delay: 1.1, uid: UID, eid: 'c3' }));
  body.push(arrowHead(im.top[0], im.top[1], 0, 1));
  body.push(edge(bd, im, { nodes, pulse: true, dur: 1, delay: 1.6, uid: UID, eid: 'c4' }));
  body.push(arrowHead(im.left[0], im.left[1], 1, 0));
  body.push(cap(368, 274, 'metadata', { size: 7.5, anchor: 'middle' }));

  const out = mk('out', 384, 356, 300, 44, 'warm', '#cbb98d', '(O, LSE) — LSE 是标准输出（3.1 §6）', null, 11);
  body.push(edge(im, out, { nodes, portFrom: im.bottom, portTo: out.top, pulse: true, dur: 1.1, delay: 2.0, uid: UID, eid: 'c5' }));
  body.push(arrowHead(out.top[0], out.top[1], 0, 1));

  body.push(cap(204, 74, 'KVCacheSpecKind 九种', { size: 8.5, anchor: 'end' }));
  body.push(cap(204, 132, '按 AttentionSelectorConfig 缓存', { size: 8.5, anchor: 'end' }));
  body.push(cap(558, 74, '对接 5.2 spec 数据类', { size: 8.5 }));
  body.push(cap(558, 132, '不是每步一次', { size: 8.5 }));
  body.push(cap(204, 262, '单项支持 ≠ 组合合法', { size: 8.5, anchor: 'end' }));
  body.push(cap(204, 382, 'split-KV / cascade / absorbed MLA', { size: 8.5, anchor: 'end' }));

  body.push(cap(36, 416, 'block size 偏好：默认 64（config/cache.py L185）· mla/sparse_swa 返回 256 = 偏好覆盖 · cpu_mla 只接受 16 = supports_block_size 硬约束 + 平台强制', { size: 9 }));
  body.push(cap(36, 432, '最终 b = 内存侧权衡（2.1 式 7）与 kernel 访存粒度侧约束的交集，不是任一单独最优 —— 式 (6)(7) 的代码接缝', { size: 9 }));

  return scene(720, 444, body, { label: 'attention 调用链：配置与 KV spec 种类经 selector 六项能力过滤选出 backend，builder 产 metadata，impl 调算子算法输出 O 与 LSE' }).svg();
}

/* ============================================================
 * 5.3 §6（block 2）— 编译与图捕获流水线
 * ============================================================ */
function compilePipeline() {
  const UID = 'i5i';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, '编译与图捕获流水线（VLLM_COMPILE = 3 + FULL_AND_PIECEWISE，V1 默认）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 9.5, ss = 7.5) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, mono: true, ts, ss });
  const chain = [
    ['p0', '模型类', 'decorators L88'],
    ['p1', 'Dynamo trace', 'FX graph'],
    ['p2', 'CompilerManager', 'split_graph L580'],
    ['p3', '逐段 Inductor', 'Interpreter L714'],
    ['p4', 'PiecewiseBackend', 'RangeEntry L80'],
    ['p5', 'CUDAGraphWrapper', 'CUDAGraphEntry L127'],
  ].map(([id, t, s], i) => mk(id, 52 + i * 106, 48, 96, 56, i === 3 ? 'cool' : 'cool2', i === 3 ? '#aebcd2' : '#9fb0c6', t, s, 8.5, 7));
  for (let i = 0; i < 5; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(360, 124, '切分点 = partition_rules.py（attention 算子）· passes/：fusion / collective_fusion（编译器级通信-计算重叠）', { size: 9, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 140, w: 648, h: 96, tone: 'seal', label: '运行时：replay 段 1 → attention（eager）→ replay 段 2 → … 逐层重复' }));
  const r1 = mk('r1', 52, 170, 180, 48, 'cool', '#aebcd2', 'replay 段 1', 'norm+qkv+cast 子图（静态 shape）', 10.5, 7.5);
  const at = mk('at', 268, 170, 180, 48, 'bad', '#cf9d92', 'attention（eager）', '读当前 T / block table', 10.5, 7.5);
  const r2 = mk('r2', 484, 170, 180, 48, 'cool', '#aebcd2', 'replay 段 2', 'o+FFN+norm 子图', 10.5, 7.5);
  [[r1, at, 1.2], [at, r2, 1.6]].forEach(([a, b, dl]) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `r${dl}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(zone({ x: 36, y: 252, w: 648, h: 76, label: '两个索引键不要混' }));
  mk('k1', 52, 280, 300, 36, 'warm', '#cbb98d', 'RangeEntry：shape 区间 → 跑哪份编译代码', null, 9.5);
  mk('k2', 384, 280, 300, 36, 'warm', '#cbb98d', 'CUDAGraphEntry：捕获 size → 重放哪张图', null, 9.5);

  body.push(cap(36, 348, '启动代价两项：每个捕获 size 各捕一张图 × warmup（启动时间）· 图内存池 + 常驻 buffer 占 HBM —— 与 KV 容量互斥（5.2 规划须预留）', { size: 9.5 }));
  body.push(cap(36, 364, 'piecewise 依赖 VLLM_COMPILE 且 splitting_ops 非空；full graph 有无编译都支持 · FULL_DECODE_ONLY 给 PD 的 D 实例省图内存（8.2）', { size: 9.5 }));
  body.push(cap(36, 380, '锚点：compilation/{backends,piecewise_backend,cuda_graph,partition_rules}.py + config/compilation.py（CompilationMode L38 / CUDAGraphMode L165）', { size: 9 }));

  return scene(720, 392, body, { label: '编译流水线：装饰器声明入口，Dynamo 出 FX 图，按 attention 切段逐段 Inductor 编译，shape 区间选产物、捕获 size 选图，运行时静态段 replay 动态 attention eager' }).svg();
}

/* ============================================================
 * 5.3 §8（block 3）— DBO ping-pong：max + min/2，上界 4/3
 * ============================================================ */
function dboPingPong() {
  const UID = 'i5j';
  const body = [];
  body.push(defsAll(UID));
  const X = (t) => 140 + t * 52; // 52px/ms

  body.push(cap(36, 24, 'DBO ping-pong（C=6 ms · M=4 ms，半批各 C/2=3 · M/2=2）：单步 makespan = max(C,M) + min(C,M)/2', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(52, 73, '串行', { size: 9.5 }));
  body.push(cap(296, 54, 'compute C=6', { size: 8.5, anchor: 'middle' }));
  body.push(cap(556, 54, 'comm M=4', { size: 8.5, anchor: 'middle' }));
  body.push(`<g class="sig-bar" style="--i:0"><rect class="dia-bar dia-bar-ink" x="${X(0)}" y="60" width="312" height="18" rx="3"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.2"><rect class="dia-bar dia-bar-warm" x="${X(6)}" y="60" width="208" height="18" rx="3"/></g>`);
  body.push(cap(668, 73, '10 ms', { mono: true, size: 9 }));

  body.push(cap(52, 123, '半批 1', { size: 9.5 }));
  body.push(cap(52, 153, '半批 2', { size: 9.5 }));
  body.push(`<g class="sig-bar" style="--i:0.4"><rect class="dia-bar dia-bar-seal" x="${X(0)}" y="110" width="156" height="18" rx="3"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.6"><rect class="dia-bar dia-bar-warm" x="${X(3)}" y="110" width="104" height="18" rx="3"/></g>`);
  body.push(`<g class="sig-bar" style="--i:0.8"><rect class="dia-bar dia-bar-seal" x="${X(3)}" y="140" width="156" height="18" rx="3"/></g>`);
  body.push(`<g class="sig-bar" style="--i:1.0"><rect class="dia-bar dia-bar-warm" x="${X(6)}" y="140" width="104" height="18" rx="3"/></g>`);
  body.push(cap(218, 106, 'C/2=3', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(348, 106, 'M/2=2', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(374, 136, 'C/2=3', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(504, 136, 'M/2=2', { mono: true, size: 8, anchor: 'middle' }));
  body.push(`<line x1="${X(3)}" y1="104" x2="${X(3)}" y2="164" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(`<line x1="${X(6)}" y1="104" x2="${X(6)}" y2="164" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(pathPulse(`M ${X(0)} 119 H ${X(5)}`, { dur: 2, delay: 0.5 }));
  body.push(pathPulse(`M ${X(3)} 149 H ${X(8)}`, { dur: 2, delay: 1.1 }));
  body.push(cap(374, 180, '半批 2 计算与半批 1 通信重叠（ping-pong，FusedMoEModularKernel 提供 yield points）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(`<path class="dia-edge strong" d="M ${X(0)} 190 H ${X(8)}"/>`);
  body.push(`<line class="dia-edge strong" x1="${X(0)}" y1="186" x2="${X(0)}" y2="194"/>`);
  body.push(`<line class="dia-edge strong" x1="${X(8)}" y1="186" x2="${X(8)}" y2="194"/>`);
  body.push(cap(348, 206, '总长 8 ms = 6 + 2 → 加速 1.25×（C=M=5 时 7.5 ms = 4/3 上界取等）', { size: 9.5, anchor: 'middle' }));

  body.push(`<line class="dia-edge strong" x1="${X(0)}" y1="220" x2="${X(10)}" y2="220"/>`);
  [[0, '0'], [3, '3'], [5, '5'], [6, '6'], [8, '8'], [10, '10']].forEach(([t, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(t)}" y1="215" x2="${X(t)}" y2="225"/>`);
    body.push(cap(X(t), 238, lab, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(660, 252, 't (ms)', { mono: true, size: 8.5, anchor: 'end' }));

  body.push(sunkStrip(268, ['命题 3：加速 = (C+M)/(max+min/2) ≤ 4/3，C=M 取等 —— 两资源对半切的上界低于 NanoFlow 三资源流水的 2×（3.4 式 4，同参数 12/6）']));
  body.push(sealCallout(302, ['前提失效三条：通信占 SM（DeepEP dispatch/combine 干扰）· 半批 kernel 效率下降 · 步间重叠放宽上界到 (C+M)/max(C,M)']));
  body.push(cap(36, 346, 'DBO（compute↔comm，ubatching.py UBatchContext L21）≠ AsyncScheduler（CPU↔GPU，5.2 §8）；SGLang TBO/SBO 同族（6.2 §9）', { size: 9.5 }));

  return scene(720, 362, body, { label: 'DBO 时序：串行计算加通信十毫秒，两半批 ping-pong 使半批二计算与半批一通信重叠，总长八毫秒，加速上界三分之四，计算与通信等长时取到' }).svg();
}

/* ============================================================
 * 5.3 §3（afterHeading）— TP 通信时间：位点减半 × 延迟主导（签名）
 * ============================================================ */
function tpCommAccount() {
  const UID = 'i5k';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'TP 通信时间：serving 没有 backward —— 每层 2 处归约位点，小 batch decode 的成本几乎全是延迟', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 300, h: 200, label: '一层 transformer（只跑前向图）' }));
  const mk = (id, x, y, w, h, g, stroke, title, sub, ts = 10.5, ss = 7.5) =>
    mkCard(body, nodes, UID, { id, x, y, w, h, g, stroke, title, sub, ts, ss });
  const hin = mk('hin', 52, 70, 120, 36, 'warm', '#cbb98d', 'hidden [B, 4096]', null, 9.5);
  const ab = mk('ab', 52, 120, 120, 40, 'bad', '#cf9d92', 'attention 块', 'out 投影行切', 10.5, 7.5);
  const g1 = mk('g1', 210, 120, 100, 40, 'cool', '#aebcd2', 'g：all-reduce', '位点 1', 9.5, 7.5);
  const mb = mk('mb', 52, 176, 120, 40, 'cool', '#aebcd2', 'MLP 块', 'down 投影行切', 10.5, 7.5);
  const g2 = mk('g2', 210, 176, 100, 40, 'cool', '#aebcd2', 'g：all-reduce', '位点 2', 9.5, 7.5);
  body.push(edge(hin, ab, { nodes, portFrom: hin.bottom, portTo: ab.top, pulse: true, dur: 1, delay: 0, uid: UID, eid: 't0' }));
  body.push(arrowHead(ab.top[0], ab.top[1], 0, 1));
  body.push(edge(ab, g1, { nodes, pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 't1' }));
  body.push(arrowHead(g1.left[0], g1.left[1], 1, 0));
  body.push(edge(g1, mb, { nodes, portFrom: g1.bottom, portTo: mb.top, pulse: true, dur: 1.1, delay: 0.7, uid: UID, eid: 't2' }));
  body.push(arrowHead(mb.top[0], mb.top[1], 0, 1));
  body.push(edge(mb, g2, { nodes, pulse: true, dur: 1.1, delay: 1.1, uid: UID, eid: 't3' }));
  body.push(arrowHead(g2.left[0], g2.left[1], 1, 0));
  body.push(cap(186, 232, '2 位点/层 × L=32 → 每步 64 处归约（命题 1）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 262, 'f 前向恒等（归约在其反向）——', { size: 8.5 }));
  body.push(cap(36, 276, '推理图里只有 g 触发；training 每层 4 次，serving 减半', { size: 8.5 }));

  body.push(cap(372, 64, '消息量（式 2）：M_msg = 2·B·d_model（bf16）', { mono: true, size: 9.5 }));
  body.push(cap(372, 88, 'decode B=64 → 512 KiB · B=1 → 8 KiB', { mono: true, size: 9.5 }));
  body.push(cap(372, 106, 'prefill T=4096 → 32 MiB（decode B=64 的 64×）', { mono: true, size: 9.5 }));
  body.push(cap(372, 134, 'τ_TP = 2L·(τ_lat + 2(t−1)/t · M/BW)（式 3）', { mono: true, size: 9.5 }));
  body.push(cap(372, 152, 't=8 · τ_lat=5 μs（教学值）· NVLink 900 GB/s', { size: 9 }));

  // 延迟/带宽分解条：0.8px/μs
  body.push(cap(372, 176, 'B=64：64 × (5 + 1.02) = 385 μs', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="372" y="182" width="256" height="14" rx="3"/>`);
  body.push(`<g class="sig-bar" style="--i:0.3"><rect class="dia-bar dia-bar-seal" x="631" y="182" width="52" height="14" rx="3"/></g>`);
  body.push(cap(372, 208, '延迟 320 μs（83%）+ 带宽 65 μs', { mono: true, size: 8 }));
  body.push(cap(372, 226, 'B=1：64 × (5 + 0.016) = 321 μs', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="372" y="232" width="256" height="14" rx="3"/>`);
  body.push(`<g class="sig-bar" style="--i:0.6"><rect class="dia-bar dia-bar-seal" x="631" y="232" width="2" height="14" rx="1"/></g>`);
  body.push(cap(372, 258, '消息缩 64×，时间只降 16.7% —— 延迟项与消息量无关', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(372, 272, '条长 ∝ 时间（0.8px/μs）；B=1 带宽项 0.016 μs 不足 1px，示意下限 2px', { size: 7.5, color: 'var(--ink-faint)' }));
  body.push(cap(372, 290, 'prefill：64 × (5 + 65.2) = 4.50 ms —— 带宽项主导，与 decode 相反', { size: 9 }));

  body.push(cap(36, 312, '基准：2.55%（385 μs / 15.1 ms）与 6.67%（321 μs / 4.81 ms）的分母是单卡基线；TP 后步时本身下降、通信占比上升 —— 度数选择与 TPOT 全量计算见 8.1', { size: 9 }));
  body.push(cap(36, 330, 'SP 变体：归约原语换 reduce-scatter + all-gather 对 —— 原语数翻倍但位点仍是每层 2 处（命题计位点非 kernel 数）；vocab parallel embedding 另加 1 处', { size: 9 }));
  body.push(cap(36, 348, '三条归约路径（§4）：NCCL 默认回退 · CustomAllreduce L120（should_custom_ar L511）· SymmMem L29 —— decode 小消息压延迟项、prefill 大消息压带宽项', { size: 9 }));

  return scene(720, 362, body, { label: 'TP 通信时间：一层前向只有 attention 与 MLP 两处 g 归约，decode 消息量随 batch 缩但延迟项不变，三百八十五微秒中三百二十是延迟' }).svg();
}

/* ============================================================
 * 5.3 §2（afterHeading）— 并行度 → 通信组 × DP attention 拓扑
 * 原文：四显式字段；每 DP rank 独立 EngineCore+scheduler；
 *       MoE 走 EP 组；DPSyncState 跨 rank 协商 CUDA graph
 * ============================================================ */
function dpAttention() {
  const UID = 'i5t';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '四个并行度 → 通信组：DP attention 改的是进程拓扑，不只是通信组', { size: 12, color: 'var(--ink-soft)' }));

  const deg = [
    ['TP t', '每层 2 次 all-reduce'],
    ['PP p', '层间 tensor 点对点'],
    ['EP e', 'MoE dispatch/combine all-to-all'],
    ['DP d', 'attention 独立 · MoE 前 all-gather'],
  ];
  deg.forEach(([t, s], i) => {
    mkCard(body, nodes, UID, { id: `g${i}`, x: 36 + i * 164, y: 48, w: 148, h: 48, g: 'cool', stroke: '#aebcd2', title: t, sub: s, ts: 11, ss: 7 });
  });
  body.push(cap(36, 112, '配置在 config/parallel.py 显式字段 + auto 解析器；CP 分 prefill / decode 两字段；通信组 = GroupCoordinator（rank 集合 + 原语封装）', { size: 9 }));

  // DP attention 拓扑：两个 rank 各自独立调度 + attention，MoE 汇入 EP 组
  body.push(gradCard(UID, 'panel', 36, 128, 300, 130, '#cbb98d'));
  body.push(cap(52, 148, 'DP rank 0', { size: 10, weight: '650' }));
  const c0 = mkCard(body, nodes, UID, { id: 'c0', x: 52, y: 158, w: 268, h: 36, g: 'cool2', stroke: '#9fb0c6', title: 'EngineCore + scheduler（独立）', sub: 'DPEngineCoreProc L2592', ts: 10, ss: 7 });
  const a0 = mkCard(body, nodes, UID, { id: 'a0', x: 52, y: 204, w: 268, h: 36, g: 'warm', stroke: '#cbb98d', title: 'attention：只算自己那批请求', sub: '无跨 rank attention 通信', ts: 10, ss: 7 });
  body.push(gradCard(UID, 'panel', 384, 128, 300, 130, '#cbb98d'));
  body.push(cap(400, 148, 'DP rank 1', { size: 10, weight: '650' }));
  const c1 = mkCard(body, nodes, UID, { id: 'c1', x: 400, y: 158, w: 268, h: 36, g: 'cool2', stroke: '#9fb0c6', title: 'EngineCore + scheduler（独立）', sub: '每 DP rank 一个', ts: 10, ss: 7 });
  const a1 = mkCard(body, nodes, UID, { id: 'a1', x: 400, y: 204, w: 268, h: 36, g: 'warm', stroke: '#cbb98d', title: 'attention：只算自己那批请求', sub: 'KV 不跨 rank 切分', ts: 10, ss: 7 });
  body.push(edge(c0, a0, { nodes, portFrom: c0.bottom, portTo: a0.top, pulse: true, dur: 1, delay: 0.2, uid: UID, eid: 'd0' }));
  body.push(edge(c1, a1, { nodes, portFrom: c1.bottom, portTo: a1.top, pulse: true, dur: 1, delay: 0.4, uid: UID, eid: 'd1' }));

  const moe = mkCard(body, nodes, UID, { id: 'moe', x: 150, y: 274, w: 420, h: 40, g: 'bad', stroke: '#cf9d92', title: 'MoE 走 EP 组 all-to-all：全部 rank 进入配对的同一次调用', sub: 'DPSyncState（dp_utils.py）跨 rank 协商 CUDA graph', ts: 10.5, ss: 7.5 });
  body.push(edge(a0, moe, { nodes, portFrom: a0.bottom, portTo: moe.left, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'm0' }));
  body.push(edge(a1, moe, { nodes, portFrom: a1.bottom, portTo: moe.right, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'm1' }));

  body.push(sealCallout(330, ['图捕获必须组内一致：各 rank 按本地 batch 独立选图会让集合通信配对错位 —— 这一步走哪张图是组内决定']));
  body.push(cap(36, 372, 'MLA 倾向 DP attention：单 KV head 切不动 TP、KV 复制问题 —— 通信与容量计算见 8.1', { size: 9.5 }));
  body.push(cap(36, 390, '坑：SGLang 无 --enable-dp-attention 字段（由 attn_dp_size > 1 派生）—— 两引擎配置面不可互译', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 406, body, { label: 'DP attention 拓扑：每个 DP rank 独立 EngineCore 与调度器，attention 各算各的请求，MoE 汇入 EP 组 all-to-all，CUDA graph 跨 rank 协商保持一致' }).svg();
}

/* ============================================================
 * 5.3 §4（afterHeading）— 三条归约路径门控分派 + EP manager 族
 * ============================================================ */
function reducePaths() {
  const UID = 'i5u';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '谁来搬归约：三条路径门控分派 —— 未命中回退 NCCL', { size: 12, color: 'var(--ink-soft)' }));

  const entry = mkCard(body, nodes, UID, { id: 'en', x: 250, y: 48, w: 220, h: 44, g: 'cool2', stroke: '#9fb0c6', title: 'GroupCoordinator.all_reduce L730', sub: 'CudaCommunicator 分派', ts: 10.5, ss: 7.5 });
  const gate1 = mkCard(body, nodes, UID, { id: 'g1', x: 100, y: 112, w: 240, h: 36, g: 'warm', stroke: '#cbb98d', title: 'should_custom_ar L511', sub: '消息大小 × 组内互联能力', ts: 10, ss: 7 });
  const gate2 = mkCard(body, nodes, UID, { id: 'g2', x: 380, y: 112, w: 240, h: 36, g: 'warm', stroke: '#cbb98d', title: 'should_use_symm_mem L130', sub: 'PyTorch symmetric memory 能力', ts: 10, ss: 7 });
  body.push(edge(entry, gate1, { nodes, portFrom: entry.bottom, portTo: gate1.top, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'e1' }));
  body.push(edge(entry, gate2, { nodes, portFrom: entry.bottom, portTo: gate2.top, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'e2' }));

  const paths = [
    ['custom allreduce', '压多跳延迟 · 进图须 register_graph_buffers', 'bad', '#cf9d92'],
    ['symmetric memory', 'SymmMemCommunicator L29 · all_reduce L140', 'ok', '#a9bfa9'],
    ['NCCL（默认回退）', 'ring / tree 集合通信 · 带宽项近最优', 'cool', '#aebcd2'],
  ];
  const pcards = paths.map(([t, s, g, st], i) =>
    mkCard(body, nodes, UID, { id: `p${i}`, x: 36 + i * 216, y: 172, w: 200, h: 60, g, stroke: st, title: t, sub: s, ts: 10.5, ss: 7 }));
  body.push(edge(gate1, pcards[0], { nodes, portFrom: gate1.bottom, portTo: pcards[0].top, pulse: true, dur: 1, delay: 0.7, uid: UID, eid: 'p0e' }));
  body.push(edge(gate2, pcards[1], { nodes, portFrom: gate2.bottom, portTo: pcards[1].top, pulse: true, dur: 1, delay: 0.9, uid: UID, eid: 'p1e' }));
  body.push(cap(560, 164, '两门都未命中 → NCCL', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 244, 'custom 路径进图配对：capture L476 + register_graph_buffers L489（replay 按固定指针找对端）', { size: 8.5 }));

  // EP all-to-all manager 族
  body.push(gradCard(UID, 'panel', 36, 252, 648, 64, '#aebcd2'));
  body.push(cap(52, 272, 'EP 侧是 all-to-all：all2all.py 八类平级 manager，all2all_backend "auto" 经 _resolve_all2all_backend L128 解析', { size: 9.5, color: 'var(--ink-faint)' }));
  const fam = ['DeepEP HT/LL', 'DeepEP V2.5', 'Nixl', 'FlashInfer NVLink', 'Mori', 'MoonEP', 'AgRs'];
  fam.forEach((t, i) => {
    const n = node({ id: `f${i}`, x: 52 + i * 88, y: 282, w: 82, h: 24, role: 'plain', title: t, mono: true, titleSize: 7.5 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(sealCallout(332, ['坑：自定义归约捕进图不注册 buffer → replay 按捕获期指针访问对端，输出不随输入变或归约错位（3.4 命题 2 指针固定前提）']));
  body.push(cap(36, 374, 'decode 小消息压延迟项、prefill 大消息压带宽项 —— 同一 TP 组两阶段最优路径不同（§3）；DeepEP 当前 main 是 V2.5 统一 EPBuffer（V1 语义锚 tag v1.2.1）', { size: 9 }));

  return scene(720, 390, body, { label: '归约分派：all_reduce 入口经两个门函数选 custom allreduce 或 symmetric memory，未命中回退 NCCL；EP 侧八类 all-to-all manager 由 auto 解析' }).svg();
}

/* ============================================================
 * 5.3 §7（afterHeading）— HiSparse 驻留与 active tail 保护
 * 原文：V4.1 K=512 · T=131072 · f_hot=0.78% · 40 MiB vs 5.37 GB；
 *       B=64 2.68 vs 343.6 GB；换入 20 MiB / 0.33 ms；ACTIVE_TAIL_PAGES=2
 * ============================================================ */
function hiSparse() {
  const UID = 'i5v';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'HiSparse：GPU 只留 top-k 热行，全量 KV 常驻 host —— V4.1 设定驻留仅 0.78%', { size: 12, color: 'var(--ink-soft)' }));

  // 左：单请求容量对比
  body.push(gradCard(UID, 'panel', 36, 48, 320, 130, '#cbb98d'));
  body.push(cap(52, 68, '单请求 KV（T=131072 · K=512 · L=40）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(52, 90, '全量（host）', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0"><rect class="dia-bar dia-bar-soft" x="130" y="80" width="200" height="13" rx="3"/></g>`);
  body.push(cap(330, 76, '5.37 GB', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(52, 116, 'hot buffer（GPU）', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0.3"><rect class="dia-bar dia-bar-seal" x="130" y="106" width="2" height="13" rx="1"/></g>`);
  body.push(cap(140, 116, '2K=1024 行 = 40 MiB', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 140, 'f_hot = 2K/T = 1024/131072 = 0.78%', { mono: true, size: 9 }));
  body.push(cap(52, 160, '本 panel 以 5.37 GB 归一；hot 0.78% 不足 2px，示意下限', { size: 7.5, color: 'var(--ink-faint)' }));

  // 右：B=64 合计
  body.push(gradCard(UID, 'panel', 372, 48, 312, 130, '#aebcd2'));
  body.push(cap(388, 68, 'B=64 合计', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(388, 90, '全量（host）', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0.2"><rect class="dia-bar dia-bar-soft" x="466" y="80" width="190" height="13" rx="3"/></g>`);
  body.push(cap(656, 76, '343.6 GB', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(388, 116, 'hot（GPU）', { size: 8.5 }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect class="dia-bar dia-bar-seal" x="466" y="106" width="2" height="13" rx="1"/></g>`);
  body.push(cap(476, 116, '2.68 GB', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(388, 140, 'GPU 侧容量需求降两个数量级', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(388, 160, 'decode 不被容量约束的另一条路（2.4 §9）', { size: 8.5 }));
  body.push(cap(388, 174, '本 panel 以 343.6 GB 归一；hot 条 2px 为示意下限', { size: 7.5, color: 'var(--ink-faint)' }));

  // 换入路径
  const sw = [
    ['attention 选 top-k 512 行', 'index_topk 结果驱动换入'],
    ['换入 KκL = 20 MiB', '512 × 1024 B × 40 层（全 miss 一步）'],
    ['PCIe 64 GB/s → 0.33 ms', '与 3.1 式 (10) 主路读取量同值'],
  ];
  const swcards = sw.map(([t, s], i) =>
    mkCard(body, nodes, UID, { id: `s${i}`, x: 36 + i * 216, y: 196, w: 200, h: 52, g: i === 2 ? 'warm' : 'cool', stroke: i === 2 ? '#cbb98d' : '#aebcd2', title: t, sub: s, ts: 10, ss: 7 }));
  swcards.forEach((c, i) => {
    if (i < 2) {
      body.push(edge(c, swcards[i + 1], { nodes, pulse: true, dur: 1.1, delay: 0.3 + i * 0.3, uid: UID, eid: `w${i}` }));
      body.push(arrowHead(36 + (i + 1) * 216, 222, 1, 0));
    }
  });
  body.push(cap(36, 266, 'LRU slack 让跨步重复选中的行不换入；eager_host_mirror 让 decode 新写行立刻有 host 副本 —— 两个摊薄机制', { size: 9 }));

  // active tail 保护
  body.push(gradCard(UID, 'panel', 36, 282, 648, 76, '#cf9d92'));
  body.push(cap(52, 302, 'active tail 保护（命题 2）：外借（_unpin_pages）跳过每请求末尾 2 页', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let i = 0; i < 12; i++) {
    const x = 52 + i * 26;
    const tail = i >= 10;
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.08).toFixed(2)}"><rect x="${x}" y="312" width="22" height="16" rx="3" fill="${tail ? 'var(--seal-wash)' : 'none'}" stroke="${tail ? 'var(--seal)' : 'var(--rule)'}" stroke-width="1"/></g>`);
  }
  body.push(cap(370, 324, '末尾 2 页 = ACTIVE_TAIL_PAGES（types.py）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 348, '单步写入 ≤ 2b token → 写入页 ⊆ 末尾 2 页 → 正在写的页不被抽走；大 chunk prefill 数千 token 远超 2b=128，命题限定 decode 步', { size: 8.5 }));

  body.push(cap(36, 378, 'kv_hints = 编排协议：orchestrator 版本化 action 信封 → Request.kv_hints L85 → connector L172 → ReqContext L109（不认的版本拒绝而非误读）', { size: 9 }));

  return scene(720, 394, body, { label: 'HiSparse：单请求全量五点三七 GB 常驻 host，GPU 只留四十 MiB 热区，驻留比百分之零点七八；换入二十 MiB 走 PCIe 零点三三毫秒；末尾两页 active tail 不外借保护在途写入' }).svg();
}

/* ============================================================
 * 5.4 §2（block 0）— 投机一轮调用链：薄壳 → 四层继承 → verify/accept
 * ============================================================ */
function specCallChain() {
  const UID = 'i5l';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, '投机一轮的调用链（EAGLE / MTP 共用）：薄壳只管权重加载，propose 语义由第 4 层决定（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  const mk = (id, y, h, g, stroke, title, sub, ts = 11, ss = 7.5) =>
    mkCard(body, nodes, UID, { id, x: 250, y, w: 330, h, g, stroke, title, sub, ts, ss });
  const n0 = mk('n0', 48, 48, 'bad', '#cf9d92', 'target forward（verify，γ+1 个位置）', 'last_hidden_states / aux_hidden_states（4.5 §5 接口）');
  const n1 = mk('n1', 112, 56, 'mid', '#c6c0af', 'Eagle 18 行 / MTP 63 行薄壳', '只 override load_draft_model · MTP 另 4 个生命周期 hook（index 共享）', 11, 7);
  const n2 = mk('n2', 184, 56, 'cool', '#aebcd2', 'TargetDependentARSpeculator.propose L103', 'prepare_prefill_inputs L525 / update_draft_inputs L692', 10.5, 7.5);
  const n3 = mk('n3', 256, 48, 'cool2', '#9fb0c6', 'AutoRegressiveSpeculator', '_run_multi_step_decode L167 / _fused L321 / capture L118', 10.5, 7.5);
  const n4 = mk('n4', 320, 40, 'warm', '#cbb98d', 'draft tokens [num_reqs, γ]', null, 11);
  const n5 = mk('n5', 376, 48, 'bad', '#cf9d92', 'RejectionSampler L152', '接受前缀 + 残差重采样（4.4 命题 1 · 分布保持）');
  [[n0, n1, 0], [n1, n2, 0.4], [n2, n3, 0.8], [n3, n4, 1.2], [n4, n5, 1.6]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.1, delay: dl, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });
  body.push(cap(592, 140, '分派向上（MRO）', { size: 8.5 }));

  body.push(cap(238, 76, '消费 target 隐藏态', { size: 8.5, anchor: 'end' }));
  body.push(cap(238, 140, '不 override propose', { size: 8.5, anchor: 'end' }));
  body.push(cap(238, 212, 'Triton kernel L443 / L565', { size: 8.5, anchor: 'end' }));
  body.push(cap(238, 226, 'GPU 侧输入准备', { size: 8.5, anchor: 'end' }));
  body.push(cap(238, 284, 'draft 侧图捕获', { size: 8.5, anchor: 'end' }));
  body.push(cap(238, 404, 'verify / accept 共用', { size: 8.5, anchor: 'end' }));
  body.push(cap(592, 76, 'γ=4 · α=0.8（本章设定）', { size: 8.5 }));
  body.push(cap(592, 212, '不重跑主干', { size: 8.5 }));
  body.push(cap(592, 344, 'B(γ+1) token 预算', { size: 8.5 }));
  body.push(cap(592, 404, 'ngram 不在此链', { size: 8.5 }));

  body.push(cap(36, 448, '接受侧自适应：OnlineAcceptanceEstimator L345 → AdaptiveVerificationManager L227（动态调 γ）→ SpecDecodingStats L19 / Prom L195', { size: 9.5 }));
  body.push(cap(36, 466, '边界反例：NgramGPUSpeculator L151 自实现 propose L213（GPU n-gram 匹配，Triton _ngram_scan_kernel L21）—— 查表路线不消费 target 隐藏态', { size: 9.5 }));
  body.push(cap(36, 484, '配置三枚举正交：SpeculativeMethod L113（draft 来源）× DraftSampleMethod L123（draft 采样）× RejectionSampleMethod L122（接受规则）', { size: 9.5 }));

  return scene(720, 496, body, { label: '投机调用链：target 前向产隐藏态，薄壳分派向上到第四层 propose，自回归 draft 产 γ 个 token，拒绝采样接受前缀并残差重采样' }).svg();
}

/* ============================================================
 * 5.4 §5（block 1）— SGMV 分段 gather（签名：LoRA multi-adapter batch）
 * ============================================================ */
function sgmvSegments() {
  const UID = 'i5m';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID, [['adp0', '#f8ebe6', '#f1d8cf'], ['adp1', '#f7edde', '#f0e1c8'], ['adp2', '#e9edf2', '#d9e1ea']]));
  const TONES = [
    ['var(--seal-wash)', 'var(--seal)', 'adp0', '#cf9d92'],
    ['#f3ecdc', '#cbb98d', 'adp1', '#cbb98d'],
    ['#ecf0f6', '#aebcd2', 'adp2', '#aebcd2'],
  ];
  const ADP = [0, 0, 1, 1, 1, 2, 2, 2];

  body.push(cap(36, 24, 'SGMV 分段 gather（n_adp=3 · 一个 linear 位点）：adapter 维成为 kernel 内分段索引，而非 launch 维', { size: 12, color: 'var(--ink-soft)' }));

  ADP.forEach((a, i) => {
    const x = 52 + i * 72;
    const [fill, stroke] = TONES[a];
    body.push(`<rect x="${x}" y="56" width="64" height="36" rx="8" fill="${fill}" stroke="${stroke}" stroke-width="1.1"/>`);
    body.push(`<text class="dia-title dia-mono" x="${x + 32}" y="72" text-anchor="middle" font-size="11">t${i + 1}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 32}" y="86" text-anchor="middle" font-size="7.5">adp ${a}</text>`);
  });
  [[52, 188], [196, 404], [412, 620]].forEach(([x1, x2]) => {
    body.push(`<path class="dia-edge" d="M ${x1} 96 V 102 H ${x2} V 96"/>`);
  });

  const segCards = (y, prefix, role) => [52, 196, 412].map((x, i) => {
    const w = i === 0 ? 136 : 208;
    return mkCard(body, nodes, UID, { id: `${prefix}${i}`, x, y, w, h: 40, g: TONES[i][2], stroke: TONES[i][3], title: `段 ${i} @ ${prefix === 'wd' ? 'W_down' : 'W_up'}[${i}]`, mono: true, ts: 9.5 });
  });
  const wd = segCards(124, 'wd');
  const wu = segCards(190, 'wu');
  const centers = [120, 300, 516];
  centers.forEach((cx, i) => {
    body.push(edge([cx, 102], [cx, 124], { pulse: true, dur: 1, delay: 0.2 + i * 0.2, uid: UID, eid: `g${i}` }));
    body.push(arrowHead(cx, 124, 0, 1));
    body.push(edge(wd[i], wu[i], { nodes, portFrom: wd[i].bottom, portTo: wu[i].top, pulse: true, dur: 1, delay: 1.0 + i * 0.2, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(cx, 190, 0, 1));
    body.push(edge([cx, 230], [cx, 252], { pulse: true, dur: 1, delay: 1.8 + i * 0.15, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(cx, 252, 0, 1));
  });
  body.push(cap(684, 118, 'shrink · 一次 launch', { size: 8.5, anchor: 'end' }));
  body.push(cap(684, 184, 'expand · 一次 launch', { size: 8.5, anchor: 'end' }));
  body.push(cap(684, 246, 'addon ⊕ base 输出', { size: 8.5, anchor: 'end' }));

  const base = mkCard(body, nodes, UID, { id: 'base', x: 52, y: 252, w: 632, h: 44, g: 'cool', stroke: '#aebcd2', title: 'base GEMM：全部 8 个 token 共享 W，只读一份（命题 2：base 流量与 n_adp 无关）', sub: 'y = Wx + W_up(W_down x) —— LoRA addon 与 base GEMM 在不同 kernel（r=16 增量 FLOPs 仅 0.5–0.78%）', ts: 11, ss: 8 });

  body.push(cap(110, 326, 'naive 2·n_adp·n_site = 44800 次 launch × 5 μs = 224 ms', { size: 8.5 }));
  body.push(cap(52, 341, 'naive', { size: 9 }));
  body.push(`<g class="sig-bar" style="--i:0"><rect class="dia-bar dia-bar-soft" x="110" y="332" width="500" height="14" rx="3"/></g>`);
  body.push(cap(52, 367, 'SGMV', { size: 9 }));
  body.push(`<g class="sig-bar" style="--i:0.4"><rect class="dia-bar dia-bar-seal" x="110" y="358" width="5" height="14" rx="2"/></g>`);
  body.push(cap(124, 369, '2·n_site = 448 次 = 2.24 ms —— 差 100×（恰为 n_adp）；已占 15.1 ms 步时 14.8% → 须进 CUDA Graph 或进一步融合', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(110, 386, '条长 ∝ 时间：500 px = 224 ms，SGMV 条同比例 5 px = 2.24 ms（恰 100×）', { size: 7.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 398, '驻留容量（式 4）：n_hot=8 → 0.72 GB · 100 → 9.02 GB · 1000 → 90.2 GB > 单卡 HBM 80 GB —— S-LoRA：adapter 主存常驻、按需取 + Unified Paging', { size: 9.5 }));
  body.push(cap(36, 416, '命题 3：block hash extra keys 含 lora / mm → 不同 adapter 同 prompt 也不共享 prefix cache 块 —— 命中率计算须按 adapter 分组（2.2）', { size: 9.5 }));
  body.push(cap(36, 434, 'vLLM 生产 kernel = 自有 Triton shrink + expand（lora/ops/triton_ops/）；Punica master 快照 sgmv_expand 未实现 —— 机制按论文 SGMV 讲', { size: 9.5 }));
  body.push(cap(36, 452, '全模型计算（8B · r=16）：45.09 M 参数 / 90.2 MB = base 权重 0.56% —— 算力与权重流量都是小量，贵的是 kernel 数（先数 launch 再算字节）', { size: 9.5 }));

  return scene(720, 464, body, { label: 'SGMV 分段：八个 token 按三个 adapter 染色分段，shrink 与 expand 各一次 launch 按段 gather 权重，base GEMM 全批共享一份，launch 数从四万四千八降到四百四十八' }).svg();
}

/* ============================================================
 * 5.4 §6（block 2）— colocate RL rollout：sleep → 更新 → wake_up
 * ============================================================ */
function sleepWakeCycle() {
  const UID = 'i5n';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 24, 'colocate RL rollout 一轮：sleep 释放物理页（保留虚拟地址）→ 训练器占卡更新权重 → wake_up 按 tags 恢复', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 208, h: 130, label: 'rollout 阶段' }));
  body.push(zone({ x: 256, y: 40, w: 208, h: 130, tone: 'seal', label: '训练阶段' }));
  body.push(zone({ x: 476, y: 40, w: 208, h: 130, label: '恢复阶段' }));
  const mk = (id, x, g, stroke, title, sub) =>
    mkCard(body, nodes, UID, { id, x, y: 66, w: 176, h: 44, g, stroke, title, sub, ts: 11.5, ss: 8 });
  const p1 = mk('p1', 52, 'bad', '#cf9d92', '引擎正常 serving', '权重 + KV 占 56.1 GB');
  const p2 = mk('p2', 272, 'cool', '#aebcd2', '训练器占卡', '可用显存 23.9 → 80 GB 量级');
  const p3 = mk('p3', 492, 'ok', '#a9bfa9', 'wake_up(tags)', 'weights 池按 level 恢复');
  body.push(cap(140, 132, '权重 16.1 + KV 池 40 GB', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(140, 150, '训练器可用 23.9 GB', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(368, 132, '3.35× 显存交还', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(368, 150, 'weight_transfer/ engines 更新', { size: 8 }));
  body.push(cap(584, 132, 'KV 池必重建（命题 4）', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(584, 150, 'set_weight_version / checksums', { mono: true, size: 7.5, anchor: 'middle' }));
  [[p1, p2, 0.2, 'sl'], [p2, p3, 1.2, 'wk']].forEach(([a, b, dl, eid]) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.4, delay: dl, uid: UID, eid }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  const cm = mkCard(body, nodes, UID, { id: 'cm', x: 256, y: 186, w: 208, h: 48, g: 'warm', stroke: '#cbb98d', title: 'CuMemAllocator L62', sub: 'CUDA VMM：tag 分池 weights / kv_cache', ts: 11, ss: 7.5 });
  const cmPath = 'M 368 110 V 118 H 292 V 178 H 368 V 186';
  body.push(`<path class="dia-edge dash" d="${cmPath}"/>`);
  body.push(pathPulse(cmPath, { dur: 1.6, delay: 0.7 }));
  body.push(arrowHead(cm.top[0], cm.top[1], 0, 1));
  body.push(cap(476, 206, '释放物理页 · 保留虚拟地址', { size: 8.5 }));
  body.push(cap(476, 220, 'wake_up 重新映射（内容不保证）', { size: 8.5 }));

  const loop = 'M 668 88 H 700 V 252 H 140 V 170';
  body.push(`<path class="dia-edge strong" d="${loop}"/>`);
  body.push(pathPulse(loop, { dur: 2.6, delay: 2.0 }));
  body.push(arrowHead(140, 170, 0, -1));
  body.push(cap(400, 266, '下一轮 rollout —— KV 重建：重算 prefill 或经 connector 取回（§4）', { size: 9, anchor: 'middle' }));

  body.push(cap(52, 296, '显存交还（colocate · 80 GB 单卡，教学部署值）：', { size: 9.5 }));
  body.push(cap(166, 306, '权重 16.1', { size: 8, anchor: 'middle' }));
  body.push(cap(366, 306, 'KV 池 40', { size: 8, anchor: 'middle' }));
  body.push(cap(592, 306, '训练器 23.9', { size: 8, anchor: 'middle' }));
  body.push(cap(52, 321, 'sleep 前', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="110" y="310" width="113" height="14" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="226" y="310" width="280" height="14" rx="3"/>`);
  body.push(`<rect x="509" y="310" width="167" height="14" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="3 3"/>`);
  body.push(cap(390, 336, 'sleep 后：训练器可用 ~80 GB 量级（3.35×）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(52, 351, 'sleep 后', { size: 9 }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect class="dia-bar dia-bar-ink" x="110" y="340" width="560" height="14" rx="3"/></g>`);

  body.push(cap(36, 374, '命题 4：sleep 释放 kv_cache 池物理页 → wake_up 重映射后内容未定义 —— 沿用旧 block table 直接 decode 会静默损坏；必须重建或经 connector 取回', { size: 9.5 }));
  body.push(cap(36, 392, 'weights 池按 level 保留到 host → wake_up 可恢复原权重（内容由 host 副本保证）；KV 池无此路径（除非事先经 offload / connector 存出）', { size: 9.5 }));
  body.push(cap(36, 410, 'SGLang 对照：release / resume_memory_occupation（6.3 §7）—— 权重更新后必须 flush KV cache：权重是 cache 版本元组的分量（2.4 §8）', { size: 9.5 }));
  body.push(cap(36, 428, 'sleep 链：LLM.sleep L853 → EngineCore.sleep L1103 → Worker.sleep L351；wake_up：L897 → L1156 → L389(tags) —— CuMemAllocator 按 tag 操作', { size: 9 }));

  return scene(720, 440, body, { label: 'colocate 循环：rollout 后 sleep 按 tag 释放物理页训练器占卡更新权重，wake_up 恢复权重但 KV 池必须重建，显存交还三点三五倍' }).svg();
}

/* ============================================================
 * 5.4 §1（afterHeading）— 八特性挂载 step 链位点
 * ============================================================ */
function featureMount() {
  const UID = 'i5w';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '八个特性挂在 step 链的不同位点 —— 挂错位置就把 CPU 工作塞进 GPU 关键路径', { size: 12, color: 'var(--ink-soft)' }));

  // 特性芯片（按位点分列；暖 = CPU 侧，冷 = GPU 侧）
  const chip = (id, x, y, w, t, g, stroke) =>
    mkCard(body, nodes, UID, { id, x, y, w, h: 26, g, stroke, title: t, ts: 8.5, rx: 6 });
  chip('f1', 140, 56, 164, '结构化输出：取 bitmask', 'warm', '#cbb98d');
  chip('f2', 140, 88, 164, 'KV offload：lookup/prepare', 'warm', '#cbb98d');
  chip('f3', 140, 120, 164, '多模态：encoder 调度', 'warm', '#cbb98d');
  chip('f4', 316, 56, 176, '投机：draft propose + verify', 'cool', '#aebcd2');
  chip('f5', 316, 88, 176, 'LoRA：每个 linear 位点', 'cool', '#aebcd2');
  chip('f6', 316, 120, 176, '多模态：encoder 前向', 'cool', '#aebcd2');
  chip('f7', 316, 152, 176, 'KV offload：load/store', 'cool', '#aebcd2');
  chip('f8', 500, 56, 164, 'sampling 链', 'cool', '#aebcd2');
  chip('f9', 500, 88, 164, '投机：accept', 'cool', '#aebcd2');
  chip('f10', 500, 120, 164, '结构化输出：应用 mask', 'warm', '#cbb98d');

  // step 链
  const chain = [
    ['add_request', 36, 124],
    ['schedule', 172, 124],
    ['execute_model', 308, 124],
    ['sample_tokens', 444, 124],
    ['update_from_output', 580, 104],
  ];
  const mcards = chain.map(([t, x, w], i) =>
    mkCard(body, nodes, UID, { id: `c${i}`, x, y: 230, w, h: 44, g: 'cool2', stroke: '#9fb0c6', title: t, mono: true, ts: i === 4 ? 8 : 9.5 }));
  mcards.forEach((c, i) => {
    if (i < 4) {
      body.push(edge(c, mcards[i + 1], { nodes, pulse: true, dur: 1, delay: i * 0.25, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(chain[i + 1][1], 252, 1, 0));
    }
  });
  // 挂载连线
  body.push(`<path class="dia-edge dash" d="M 222 146 V 230"/>`);
  body.push(`<path class="dia-edge dash" d="M 404 178 V 230"/>`);
  body.push(`<path class="dia-edge dash" d="M 582 146 V 210 H 506 V 230"/>`);
  body.push(`<path class="dia-edge dash" d="M 632 274 V 292"/>`);
  chip('f11', 560, 292, 124, '结构化输出：推进状态', 'warm', '#cbb98d');
  chip('f12', 36, 292, 210, 'sleep/wake_up：引擎级（不在单步链内）', 'ok', '#a9bfa9');
  chip('f13', 260, 292, 190, 'metrics：每步 stats + 周期导出', 'ok', '#a9bfa9');

  body.push(cap(36, 344, '暖色 = CPU 侧工作 · 冷色 = GPU 侧工作 —— 结构化输出的 CPU 填充藏进 GPU 前向（§3）；sleep 与 metrics 是引擎级/横切面', { size: 9.5 }));

  return scene(720, 360, body, { label: '特性挂载：schedule 挂结构化输出取 mask、KV offload 查找、encoder 调度；execute_model 挂投机、LoRA、encoder 前向、KV 载入；sample 挂采样链与接受；update 挂自动机推进；sleep 与 metrics 在引擎级' }).svg();
}

/* ============================================================
 * 5.4 §3（afterHeading）— grammar bitmask 生产与异步填充
 * 原文：B×V/8 = 1 MiB（V=131072 · B=64 · 每请求 16 KiB）；
 *       填充排在 non_block execute_model 之后；传输 16.4 μs；
 *       trim_spec_tokens / rollback 两个投机交互点
 * ============================================================ */
function grammarBitmask() {
  const UID = 'i5x';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '结构化输出：每步 1 MiB 合法性 mask 必须在采样前就绪 —— CPU 填充藏进 GPU 前向', { size: 12, color: 'var(--ink-soft)' }));

  const prod = [
    ['grammar 编译自动机', '请求级 · grammar_init L173'],
    ['每步位图：合法 1 / 非法 0', 'grammar_bitmask L374'],
    ['B×V/8 = 1 MiB', 'V=131072 · B=64 · 每请求 16 KiB'],
  ];
  const pcards = prod.map(([t, s], i) =>
    mkCard(body, nodes, UID, { id: `p${i}`, x: 36 + i * 216, y: 48, w: 200, h: 52, g: i === 2 ? 'warm' : 'cool', stroke: i === 2 ? '#cbb98d' : '#aebcd2', title: t, sub: s, ts: 10.5, ss: 7.5 }));
  pcards.forEach((c, i) => {
    if (i < 2) {
      body.push(edge(c, pcards[i + 1], { nodes, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `g${i}` }));
      body.push(arrowHead(36 + (i + 1) * 216, 74, 1, 0));
    }
  });

  // step 时序：填充与 forward 重叠
  body.push(gradCard(UID, 'panel', 36, 120, 648, 104, '#aebcd2'));
  body.push(cap(52, 140, 'EngineCore.step() L714 的序列：bitmask 取用排在非阻塞 execute_model 之后', { size: 9.5, color: 'var(--ink-faint)' }));
  const seq = [
    ['schedule', 52, 110, 'cool2', '#9fb0c6'],
    ['execute_model(non_block)', 186, 160, 'cool', '#aebcd2'],
    ['CPU 填 bitmask ∥ GPU 前向', 370, 170, 'warm', '#cbb98d'],
    ['sample_tokens', 564, 110, 'bad', '#cf9d92'],
  ];
  const qcards = seq.map(([t, x, w, g, st], i) =>
    mkCard(body, nodes, UID, { id: `q${i}`, x, y: 152, w, h: 40, g, stroke: st, title: t, ts: 9.5 }));
  qcards.forEach((c, i) => {
    if (i < 3) {
      body.push(edge(c, qcards[i + 1], { nodes, pulse: true, dur: 1, delay: 0.4 + i * 0.3, uid: UID, eid: `t${i}` }));
      body.push(arrowHead(seq[i + 1][1], 172, 1, 0));
    }
  });
  body.push(cap(360, 212, 'GPU 跑前向时 CPU 并行填充 —— sample 前必须就绪（1.4 §5「grammar 编译可异步化」的引擎兑现）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 248, '传输项：1 MiB / PCIe 64 GB/s = 16.4 μs（对 15.1 ms 步时不大）', { size: 9.5 }));
  body.push(sealCallout(262, ['真正贵的是 CPU 侧逐请求逐 token 的自动机检查与填充 —— 所以有 _async_submit_fill_bitmask L245']));

  mkCard(body, nodes, UID, { id: 'x1', x: 36, y: 302, w: 320, h: 44, g: 'mid', stroke: '#c6c0af', title: 'trim_spec_tokens L349', sub: 'draft 送 verify 前按 grammar 修剪（省 verify 算力）', ts: 10.5, ss: 7.5 });
  mkCard(body, nodes, UID, { id: 'x2', x: 380, y: 302, w: 304, h: 44, g: 'mid', stroke: '#c6c0af', title: 'rollback L294', sub: '接受前缀确定后回滚自动机到被拒分支之前', ts: 10.5, ss: 7.5 });
  body.push(cap(36, 366, '与投机的两个交互点；accept_tokens 每步推进自动机：mask + 推进缺一则合法性不变式破产（1.4 命题 5）', { size: 9.5 }));

  return scene(720, 382, body, { label: 'bitmask 生产与填充：grammar 编译自动机产每步位图，六十四请求乘十三万一千零七十二词表除八得一 MiB；填充排在非阻塞前向之后与 GPU 并行，采样前就绪；与投机有修剪和回滚两个交互点' }).svg();
}

/* ============================================================
 * 5.4 §4（afterHeading）— kv_offload 两模块分工
 * ============================================================ */
function offloadSplit() {
  const UID = 'i5y';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'KV offload 两套模块：分层多后端框架 vs 单一 CPU connector 简化实现', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 320, 150, '#cbb98d'));
  body.push(cap(52, 68, 'v1/kv_offload/ — 分层框架', { size: 10.5, weight: '650' }));
  mkCard(body, nodes, UID, { id: 'a1', x: 52, y: 80, w: 288, h: 40, g: 'cool', stroke: '#aebcd2', title: 'OffloadingManager ABC L329', sub: 'Medium · Locality · TierFilter · ReqContext（含 kv_hints）', ts: 10, ss: 7 });
  mkCard(body, nodes, UID, { id: 'a2', x: 52, y: 128, w: 140, h: 56, g: 'warm', stroke: '#cbb98d', title: 'cpu/', sub: 'CPUOffloadingManager L55 · LRU/ARC', ts: 10, ss: 7 });
  mkCard(body, nodes, UID, { id: 'a3', x: 200, y: 128, w: 140, h: 56, g: 'warm', stroke: '#cbb98d', title: 'tiering/', sub: 'TieringManager L277 · fs/obj/p2p/kvcr', ts: 10, ss: 7 });

  body.push(gradCard(UID, 'panel', 372, 48, 312, 150, '#aebcd2'));
  body.push(cap(388, 68, 'v1/simple_kv_offload/ — 简化实现', { size: 10.5, weight: '650' }));
  mkCard(body, nodes, UID, { id: 'b1', x: 388, y: 80, w: 280, h: 40, g: 'cool', stroke: '#aebcd2', title: 'SimpleCPUOffloadScheduler L143', sub: 'scheduler 侧 manager', ts: 10, ss: 7 });
  body.push(cap(388, 140, 'connector 本体不在该目录，而在', { size: 8.5 }));
  body.push(cap(388, 156, 'kv_transfer/kv_connector/v1/', { mono: true, size: 8.5 }));
  body.push(cap(388, 172, 'simple_cpu_offload_connector.py L81', { mono: true, size: 8.5 }));
  body.push(cap(388, 188, '（实现 KVConnectorBase_V1 + SupportsHMA）', { size: 8 }));

  // 公式 ↔ 抽象对应
  body.push(cap(36, 222, '2.4 的公式落在哪个抽象上：', { size: 9.5 }));
  const maps = [
    ['命中率加权成本', 'policies{lru,arc}'],
    ['临界带宽 BW*', 'Medium / Locality'],
    ['传输带宽需求', 'CopyPlan / Transfer'],
    ['写回背压', 'backpressure.py'],
    ['重叠窗口', 'async_lookup.py'],
  ];
  maps.forEach(([t, s], i) => {
    const x = 36 + i * 130;
    mkCard(body, nodes, UID, { id: `m${i}`, x, y: 234, w: 122, h: 48, g: 'mid', stroke: '#c6c0af', title: t, sub: s, ts: 8.5, ss: 7 });
  });

  body.push(sunkStrip(300, ['容量驱动（全量 KV 块都可能换入换出）vs attention 驱动（HiSparse 只换 top-k 行，5.3 §7）']));
  body.push(cap(36, 342, '两模块在 vLLM 侧并存，经 connector 层组合（MultiConnector，5.3 §9）；写路径限速/背压，不挤占读带宽', { size: 9.5 }));

  return scene(720, 358, body, { label: 'offload 两模块：kv_offload 是分层框架含 cpu 与 tiering 两后端，simple_kv_offload 是单 CPU connector 简化实现；命中率加权、临界带宽、传输带宽、背压、重叠窗口各落一个抽象' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'inference',
    slug: '05-vllm/01-vllm-architecture',
    afterHeading: /^## 1\. /,
    title: 'CPU 开销与重叠：η_gpu 71% → 步时 7 → 5 ms（blog 1.7×）',
    svg: cpuOverlap,
  },
  {
    dim: 'inference',
    slug: '05-vllm/01-vllm-architecture',
    replacesBlock: 0,
    title: 'V1 进程架构：四类进程 × 17 进程（tp=2 · dp=4）',
    svg: processArch,
  },
  {
    dim: 'inference',
    slug: '05-vllm/01-vllm-architecture',
    afterHeading: /^## 5\. /,
    title: 'diff 协议控制面字节：1.02 MiB → 2 KiB（≈523×）',
    svg: diffProtocol,
  },
  {
    dim: 'inference',
    slug: '05-vllm/01-vllm-architecture',
    replacesBlock: 1,
    title: '一次请求完整数据流：busy loop 五段 × grammar 重叠',
    svg: requestFlow,
  },
  {
    dim: 'inference',
    slug: '05-vllm/01-vllm-architecture',
    replacesBlock: 2,
    title: 'vllm/v1 模块地图：第 1–4 章机制的文件位置',
    svg: moduleMap,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    afterHeading: /^## 2\. /,
    title: '统一 token 视图：三道钳位 × chunk 1984 · 5 步',
    svg: tokenBudget,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    afterHeading: /^## 4\. /,
    title: '抢占 recompute-only：恢复成本 133 → 34.9 ms',
    svg: preemptRecompute,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    replacesBlock: 0,
    title: 'KV 管理三层：接口 → 协调 → 逐类型（共享一个 BlockPool）',
    svg: kvThreeLayer,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    afterHeading: /^## 6\. /,
    title: 'hybrid 命中不动点：full 3072 × SWA 缩长 2944',
    svg: hybridFixedPoint,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    afterHeading: /^## 7\. /,
    title: '容量规划：48 GiB → 6144 块 × 满窗并发 3',
    svg: capacityPlan,
  },
  {
    dim: 'inference',
    slug: '05-vllm/02-vllm-scheduler-kv',
    afterHeading: /^## 8\. /,
    title: 'async placeholder：GPU 跑 N 时 CPU 排 N+1（7 → 5 ms）',
    svg: asyncPlaceholder,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    replacesBlock: 0,
    title: '执行链：executor 广播 → worker → runner 两方法分离',
    svg: execChain,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    afterHeading: /^## 2\. /,
    title: '并行度 → 通信组：DP attention 拓扑 × 图捕获组内一致',
    svg: dpAttention,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    afterHeading: /^## 3\. /,
    title: 'TP 通信时间：每层 2 位点 × 延迟项主导',
    svg: tpCommAccount,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    afterHeading: /^## 4\. /,
    title: '三条归约路径：门控分派 × EP all-to-all manager 族',
    svg: reducePaths,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    replacesBlock: 1,
    title: 'attention 调用链：六项能力筛选 → builder / impl',
    svg: attnCallChain,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    replacesBlock: 2,
    title: '编译与图捕获：shape 区间选产物 × 捕获 size 选图',
    svg: compilePipeline,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    afterHeading: /^## 7\. /,
    title: 'HiSparse：驻留 0.78% × active tail 2 页保护',
    svg: hiSparse,
  },
  {
    dim: 'inference',
    slug: '05-vllm/03-vllm-distributed',
    replacesBlock: 3,
    title: 'DBO ping-pong：makespan = max + min/2，上界 4/3',
    svg: dboPingPong,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    afterHeading: /^## 1\. /,
    title: '八特性挂载 step 链：位点决定 CPU/GPU 归属',
    svg: featureMount,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    replacesBlock: 0,
    title: '投机调用链：薄壳 → 四层继承 → verify / accept',
    svg: specCallChain,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    afterHeading: /^## 3\. /,
    title: 'grammar bitmask：1 MiB/步 × CPU 填充藏进前向',
    svg: grammarBitmask,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    afterHeading: /^## 4\. /,
    title: 'KV offload 两模块：分层框架 vs 单 CPU connector',
    svg: offloadSplit,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    replacesBlock: 1,
    title: 'SGMV 分段 gather：一份 base × n_adp 个 adapter',
    svg: sgmvSegments,
  },
  {
    dim: 'inference',
    slug: '05-vllm/04-vllm-features',
    replacesBlock: 2,
    title: 'colocate rollout：sleep → 权重更新 → wake_up（KV 必重建）',
    svg: sleepWakeCycle,
  },
];