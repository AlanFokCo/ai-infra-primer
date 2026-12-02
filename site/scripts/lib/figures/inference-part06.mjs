// inference Part 6（06-sglang）场景图：替换各章无语言围栏 ASCII 块 + 主要节补图
// 规范见 STYLE.md / QUALITY.md；组件库见 figure-kit.mjs；视觉语言对齐 gpu-p02 / inference-part02。
// 脉冲渐变：页面级 PULSE_GRAD_DEFS 固定 id；pulse delay < 3.5s；sig-cell --i ≤ 2.6。
// 块序号 = 该章第 N 个无语言围栏（0 计）；带语言伪代码围栏不画（管线自动算法面板）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 覆盖 cap() 的 fill 属性 —— 显式 color 补 inline style 提权（不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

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
// 设计化 callout：朱砂 wash 底 + 边框，取代密集 monospace dump
const callout = (x, y, w, text, { h = 26, size = 10 } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });
// 暖→冷 ramp
const RAMP = [['warm', '#f7edde', '#f0e1c8'], ['mid', '#f4f0e3', '#ece4d0'], ['cool', '#eef1f4', '#e2e7ec'], ['cold', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']];
const STROKE = { warm: '#cbb98d', mid: '#c6c0af', cool: '#aebcd2', cold: '#9fb0c6', panel: '#cbb98d', seal: '#a83228' };

// 指标卡：上标签 / 下数值（三层字级）
const tile = (UID, x, y, w, label, value, { h = 48, g = 'panel', vsize = 13, seal = false } = {}) =>
  gradCard(UID, g, x, y, w, h, STROKE[g] ?? '#c6c0af') +
  cap(x + 14, y + 17, label, { size: 8.5, color: 'var(--ink-faint)' }) +
  cap(x + 14, y + 37, value, { mono: true, size: vsize, color: seal ? 'var(--seal-deep)' : 'var(--ink)', weight: '650' });

// 左名 / 右指标双栏扫读行
const row2 = (UID, x, y, w, h, name, metric, { g = 'panel', hot = false, nsize = 10.5, msize = 11.5 } = {}) =>
  gradCard(UID, g, x, y, w, h, STROKE[g] ?? '#c6c0af') +
  `<text class="dia-title" x="${x + 14}" y="${y + h / 2 + 4}" font-size="${nsize}">${name}</text>` +
  `<text class="dia-mono" x="${x + w - 14}" y="${y + h / 2 + 4}" text-anchor="end" font-size="${msize}" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`;

// 居中双行卡（节点升级版）
const card2 = (UID, x, y, w, h, title, sub, { g = 'panel', mono = true, ts = 10, ss = 7.5 } = {}) =>
  gradCard(UID, g, x, y, w, h, STROKE[g] ?? '#c6c0af') +
  `<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${sub ? y + h / 2 - 3 : y + h / 2 + 4}" text-anchor="middle" font-size="${ts}">${title}</text>` +
  (sub ? `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="${ss}">${sub}</text>` : '');

// 居中三行卡（标题 + 两行说明）
const card3 = (UID, x, y, w, h, title, s1, s2, { g = 'panel', mono = true, ts = 10, ss = 7.2 } = {}) =>
  gradCard(UID, g, x, y, w, h, STROKE[g] ?? '#c6c0af') +
  `<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + 20}" text-anchor="middle" font-size="${ts}">${title}</text>` +
  `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + 37}" text-anchor="middle" font-size="${ss}">${s1}</text>` +
  `<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="${y + 51}" text-anchor="middle" font-size="${ss}">${s2}</text>`;

// 比例条（frac ∈ [0,1]，生长动画）
const propBar = (x, y, w, h, frac, tone = 'seal', delay = 0.2) =>
  `<g class="sig-bar" style="--i:${delay}"><rect class="dia-bar dia-bar-${tone}" x="${x}" y="${y}" width="${Math.max(2, w * frac).toFixed(1)}" height="${h}" rx="3"/></g>`;

/* ============================================================
 * 6.1 §1（block 0）— 前端 DSL × 协同设计的运行时
 * ============================================================ */
function frontendRuntime() {
  const UID = 'i6a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '前端发完整 prompt，运行时做前缀匹配与复用 —— 两层之间的契约只有一条', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 260, h: 170, label: '前端 lang/（interpreter 模式）' }));
  body.push(zone({ x: 360, y: 40, w: 324, h: 170, label: '后端 srt/（三进程 + 同进程执行体）' }));

  body.push(card2(UID, 52, 66, 228, 48, 'interpreter.py StreamExecutor', 'gen / select / fork → 描述对象 → 异步流', { g: 'warm', ts: 9.5 }));
  body.push(card2(UID, 52, 130, 228, 44, 'tracer.py（图模式）', '编译成计算图交 graph executor', { g: 'cool', ts: 9.5 }));
  body.push(cap(166, 196, 'fork 复制的是 prompt 文本，不是 KV', { size: 8.5, anchor: 'middle' }));

  body.push(card2(UID, 376, 66, 292, 36, 'TokenizerManager（文本切成 token）', null, { g: 'cool', ts: 10 }));
  body.push(card2(UID, 376, 114, 292, 44, 'Scheduler（基数树 + 调度循环）', 'TpModelWorker → ModelRunner：同进程直接调用', { g: 'warm', ts: 10 }));
  body.push(card2(UID, 376, 172, 292, 36, 'DetokenizerManager（增量拼回文本）', null, { g: 'cool', ts: 10 }));

  const P = (id, x, y, w, h) => ({ id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] });
  const it = P('it', 52, 66, 228, 48), tm = P('tm', 376, 66, 292, 36), sc = P('sc', 376, 114, 292, 44), de = P('de', 376, 172, 292, 36);
  nodes.push(it, tm, sc, de);
  body.push(edge(tm, sc, { nodes, portFrom: tm.bottom, portTo: sc.top, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 't1' }));
  body.push(arrowHead(sc.top[0], sc.top[1], 0, 1));
  body.push(cap(516, 110, 'ZMQ PUSH · TokenizedGenerateReqInput', { size: 7, anchor: 'end', mono: true }));
  body.push(edge(sc, de, { nodes, portFrom: sc.bottom, portTo: de.top, pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 't2' }));
  body.push(arrowHead(de.top[0], de.top[1], 0, 1));
  body.push(cap(510, 168, 'ZMQ PUSH · BatchTokenIDOutput', { size: 7, anchor: 'end', mono: true }));

  body.push(edge(it, tm, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'c1' }));
  body.push(arrowHead(tm.left[0], tm.left[1], 1, 0));
  body.push(cap(328, 76, '完整 prompt', { size: 8.5, anchor: 'middle' }));
  const ret = 'M 376 190 H 328 V 104 H 280';
  body.push(`<path class="dia-edge strong" d="${ret}"/>`);
  body.push(easePulse(ret, 1.3, 1.8));
  body.push(arrowHead(280, 104, -1, 0));
  body.push(cap(328, 200, '流式结果', { size: 8.5, anchor: 'middle' }));

  body.push(callout(36, 226, 648, '前端不需要知道 KV 缓存里有什么、在哪台机器 —— 命中判定全在后端基数树（match_prefix，O(T)）', { h: 28, size: 10 }));
  body.push(row2(UID, 36, 266, 316, 40, '等价程序的代码行数（论文 §2）', '2.1×', { g: 'mid' }));
  body.push(row2(UID, 368, 266, 316, 40, '多调用 workload 吞吐（论文摘要）', '至多 6.4×', { g: 'warm', hot: true }));
  body.push(cap(36, 330, 'gen / select 返回描述对象，提交异步流后才执行；取结果 s["name"] 才阻塞。fork 的副本共享前缀，Frontend Hint 先把公共前缀插进树', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 344, body, { label: 'SGLang 两层：前端 interpreter 发完整 prompt 给后端三进程链，运行时基数树做前缀匹配复用，流式结果回前端' }).svg();
}

/* ============================================================
 * 6.1 §3（block 1）— 三进程链：一次请求完整数据流
 * ============================================================ */
function threeProcessChain() {
  const UID = 'i6b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '一次请求的完整数据流：三个管理进程 + 一个同进程执行体', { size: 12.5, color: 'var(--ink-soft)' }));

  const P = (id, x, y, w, h) => ({ id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] });
  const ht = P('ht', 52, 48, 80, 56), tm = P('tm', 150, 48, 150, 56), sc = P('sc', 318, 48, 180, 56), de = P('de', 516, 48, 168, 56);
  body.push(card2(UID, 52, 48, 80, 56, 'HTTP POST', '/generate', { g: 'cool', ts: 10, ss: 8 }));
  body.push(card2(UID, 150, 48, 150, 56, 'TokenizerManager', 'L608 · tokenize L1275', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 318, 48, 180, 56, 'Scheduler', 'L513 · 收进 waiting · 组批 L4386', { g: 'warm', ts: 10.5, ss: 7 }));
  body.push(card2(UID, 516, 48, 168, 56, 'DetokenizerManager', 'L80 · event_loop L164 增量', { g: 'cool', ts: 9.5, ss: 7 }));
  nodes.push(ht, tm, sc, de);
  [[ht, tm, 0], [tm, sc, 0.3], [sc, de, 0.7]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: dl, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(cap(234, 42, 'TokenizedGenerateReqInput', { size: 7.5, anchor: 'middle', mono: true }));
  body.push(cap(497, 42, 'BatchTokenIDOutput', { size: 7.5, anchor: 'middle', mono: true }));

  body.push(zone({ x: 318, y: 120, w: 366, h: 96, label: '同进程执行体' }));
  const tp = P('tp', 334, 150, 160, 44), mr = P('mr', 510, 150, 160, 44);
  body.push(card2(UID, 334, 150, 160, 44, 'TpModelWorker L283', 'forward_batch_generation L624', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 510, 150, 160, 44, 'ModelRunner L332', 'ForwardBatch L442 → GPU', { g: 'mid', ts: 9.5, ss: 7 }));
  nodes.push(tp, mr);
  body.push(edge(sc, tp, { nodes, portFrom: sc.bottom, portTo: tp.top, pulse: true, dur: 1.1, delay: 1.0, uid: UID, eid: 'g1' }));
  body.push(arrowHead(tp.top[0], tp.top[1], 0, 1));
  body.push(cap(452, 136, '同进程直接调用', { size: 8 }));
  body.push(edge(tp, mr, { nodes, pulse: true, dur: 1.1, delay: 1.3, uid: UID, eid: 'g2' }));
  body.push(arrowHead(mr.left[0], mr.left[1], 1, 0));
  const back = 'M 590 194 V 232 H 330 V 104';
  body.push(`<path class="dia-edge" d="${back}"/>`);
  body.push(easePulse(back, 1.6, 1.8));
  body.push(arrowHead(330, 104, 0, -1));
  body.push(cap(460, 244, '结果回 Scheduler → process_batch_result L5957', { size: 8.5, anchor: 'middle' }));

  const ret = 'M 684 76 H 704 V 292 H 468';
  body.push(`<path class="dia-edge strong" d="${ret}"/>`);
  body.push(easePulse(ret, 2.1, 2));
  body.push(arrowHead(468, 292, -1, 0));
  body.push(cap(560, 286, 'BatchStrOutput · ZMQ PUSH', { size: 7.5, anchor: 'middle', mono: true }));
  const t2 = P('t2', 318, 268, 150, 48), h2 = P('h2', 150, 268, 80, 48);
  body.push(card2(UID, 318, 268, 150, 48, 'TokenizerManager', 'ReqState → HTTP stream', { g: 'warm', ts: 9.5, ss: 7.5 }));
  body.push(card2(UID, 150, 268, 80, 48, 'HTTP stream', 'SSE', { g: 'cool', ts: 9, ss: 8 }));
  nodes.push(t2, h2);
  body.push(edge(t2, h2, { nodes, portFrom: t2.left, portTo: h2.right, pulse: true, dur: 1.1, delay: 2.5, uid: UID, eid: 'r1' }));
  body.push(arrowHead(h2.right[0], h2.right[1], -1, 0));

  body.push(zone({ x: 36, y: 336, w: 648, h: 100, label: '批形态 ForwardMode（forward_mode.py L20，八值）' }));
  [['EXTEND', 52, 70], ['DECODE', 130, 70], ['MIXED', 208, 64], ['IDLE', 280, 52]].forEach(([t, x, w], i) => {
    body.push(gradCard(UID, 'cool', x, 364, w, 26, STROKE.cool, 6));
    body.push(cap(x + w / 2, 381, t, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink)' }));
  });
  body.push(cap(348, 381, 'prefill 剩余段 · 逐 token 一步 · 混批 · DP 陪跑', { size: 8.5 }));
  [['TARGET_VERIFY', 52, 104], ['DRAFT_EXTEND_V2', 164, 126], ['PREBUILT', 298, 76], ['DLLM_EXTEND', 382, 100]].forEach(([t, x, w]) => {
    body.push(gradCard(UID, 'mid', x, 396, w, 26, STROKE.mid, 6));
    body.push(cap(x + w / 2, 413, t, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink)' }));
  });
  body.push(cap(494, 413, '投机两形态 · PD 就绪 · diffusion', { size: 8.5 }));

  body.push(callout(36, 448, 648, 'IDLE 不是浪费：无序列的 rank 也要陪跑 MoE 前后的 collective；PREBUILT 只填 metadata，不进 forward', { h: 28, size: 10 }));

  return scene(720, 490, body, { label: 'SGLang 三进程链：HTTP 经 TokenizerManager ZMQ 到 Scheduler，同进程 TpModelWorker 与 ModelRunner 执行，结果经 DetokenizerManager 增量解码回 TokenizerManager 流式返回' }).svg();
}

/* ============================================================
 * 6.1 §5（block 2）— 两级池：索引表 → KV 字节
 * ============================================================ */
function twoLevelPool() {
  const UID = 'i6c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '两级池：请求级表存索引，token 级池存 KV 字节；基数树只管索引', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 300, h: 150, label: 'req_to_token [rows, max_context_len] int32' }));
  const rows = [[70, '0', null], [96, '6', null], [122, '7', 5], [148, '⋯', null]];
  rows.forEach(([y, lab, hot]) => {
    body.push(cap(52, y + 15, lab, { mono: true, size: 8 }));
    for (let j = 0; j < 6; j++) {
      const x = 76 + j * 38;
      const isHot = hot === j;
      const pad = lab === '0';
      body.push(`<rect x="${x}" y="${y}" width="34" height="22" rx="4" fill="${isHot ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${isHot ? 'var(--seal)' : pad ? 'var(--rule)' : '#c6c0af'}" stroke-width="${isHot ? 1.4 : 0.9}"${pad ? ' stroke-dasharray="2 3"' : ''}/>`);
      const val = lab === '0' ? 0 : lab === '6' ? 4231 + j : 4237 + j;
      if (lab !== '⋯') body.push(cap(x + 17, y + 15, String(val), { mono: true, size: 7.5, anchor: 'middle', color: isHot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
    }
  });
  body.push(cap(186, 182, '行 0 是 CUDA Graph 的假行：读写落这里无害', { size: 8, anchor: 'middle' }));

  body.push(zone({ x: 360, y: 40, w: 324, h: 150, label: 'token_to_kv_pool（KV 字节 · 逐层 buffer）' }));
  body.push(card2(UID, 376, 70, 292, 40, 'k_buffer[layer][4242]', '[H_kv, d_head] = [8, 128] bf16', { g: 'warm', ts: 10 }));
  body.push(card2(UID, 376, 122, 292, 40, 'v_buffer[layer][4242]', 'MHA/GQA：每 token 每层 2·H_kv·d_head·bytes', { g: 'warm', ts: 10 }));
  const kb = { id: 'kb', x: 376, y: 70, w: 292, h: 40, left: [376, 90], right: [668, 90], top: [522, 70], bottom: [522, 110] };
  const vb = { id: 'vb', x: 376, y: 122, w: 292, h: 40, left: [376, 142], right: [668, 142], top: [522, 122], bottom: [522, 162] };
  nodes.push(kb, vb);
  body.push(edge([300, 133], kb, { nodes, portTo: kb.left, pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'k' }));
  body.push(arrowHead(kb.left[0], kb.left[1], 1, 0));
  body.push(edge([300, 133], vb, { nodes, portTo: vb.left, pulse: true, dur: 1.4, delay: 0.5, uid: UID, eid: 'v' }));
  body.push(arrowHead(vb.left[0], vb.left[1], 1, 0));
  body.push(cap(186, 204, 'req_to_token[7, t] = 4242', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(522, 182, 'MLA 池只有一份 kv_buffer [rows, 1, 576]：没有因子 2', { size: 8, anchor: 'middle' }));

  body.push(card2(UID, 36, 210, 300, 44, 'TreeNode.value = [4242, 4243, …]', '索引切片：可共享、可分裂（分裂只拷索引）', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(cap(360, 232, '基数树只拿索引 —— match / split / evict', { size: 9 }));
  body.push(cap(360, 248, '都操作 value 切片，KV 字节留在池里不动', { size: 9 }));

  body.push(tile(UID, 36, 270, 208, 'KV 池 48 GiB ÷ 128 KiB/token', '393216 slot'));
  body.push(tile(UID, 256, 270, 208, '请求表 2048 × 4096 × 4 B', '32 MiB = 池的 0.065%', { vsize: 11.5 }));
  body.push(tile(UID, 476, 270, 208, 'page=1 的对齐尾部损失', '0（b=64 损 32 token）', { g: 'warm', vsize: 11.5, seal: true }));

  body.push(callout(36, 330, 648, 'slot 0、行 0、FutureMap slot 0 是同一套 padding 设计：CUDA Graph 补的假行读写全落在这里', { h: 28, size: 10 }));
  body.push(cap(36, 378, '分配器两档：token.py page=1 直接切 free_pages 前缀；paged.py page>1 索引恒页对齐，decode 按 (seq_lens−1)%page==0 开新页', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 392, body, { label: '两级池映射：请求表第七行第 t 列存 slot 四千二百四十二，指向逐层 K 与 V buffer 的同 slot；基数树节点只持索引切片' }).svg();
}

/* ============================================================
 * 6.1 §4（afterHeading）— 基数树：命中共享 / 分歧分裂 / 最旧叶先驱逐
 * ============================================================ */
function radixTree() {
  const UID = 'i6d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '压缩基数树：命中就共享，分歧就分裂，驱逐先挑最旧的叶子', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 36, w: 360, h: 288, label: '压缩 trie（page=1 · value = KV 索引）' }));
  const mk = (id, x, y, title, kind = 'locked', w = 70) => {
    const n = { id, x, y, w, h: 32, right: [x + w, y + 16], left: [x, y + 16], top: [x + w / 2, y], bottom: [x + w / 2, y + 32] };
    nodes.push(n);
    if (kind === 'evicted') {
      body.push(`<rect x="${x}" y="${y}" width="${w}" height="32" rx="12" fill="none" stroke="var(--ink-faint)" stroke-width="1.2" stroke-dasharray="3 3"/>`);
      body.push(cap(x + w / 2, y + 20, title, { mono: true, size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
    } else {
      const g = kind === 'locked' ? 'warm' : 'cool';
      body.push(gradCard(UID, g, x, y, w, 32, kind === 'locked' ? 'var(--seal)' : STROKE[g], 12));
      body.push(cap(x + w / 2, y + 20, title, { mono: true, size: 11, anchor: 'middle', color: 'var(--ink)' }));
    }
    return n;
  };
  // 压缩 trie（2.2 §3）：单孩子路径合并成一段，盒 = node.key（边标）。
  // 终态：R1=[s,a,b,c] 先插；R2 分裂 [s,a,b,c]→[s,a,b]+[c]；R3 分裂 [s,a,b]→[s,a]+[b]
  const rt = mk('rt', 170, 64, 'root', 'free');
  const sa = mk('sa', 160, 124, '[s,a]', 'locked', 90);
  const b = mk('b', 100, 196, '[b]');
  const e = mk('e', 245, 196, '[e]', 'free');
  const c = mk('c', 55, 268, '[c]', 'evicted');
  const d = mk('d', 135, 268, '[d]');
  [[rt, sa, 0, false], [sa, b, 0.6, false], [sa, e, 0, true], [b, c, 0, true], [b, d, 0.9, false]].forEach(([f, t, dl, dash], i) => {
    body.push(edge(f, t, { nodes, portFrom: f.bottom, portTo: t.top, pulse: !dash, dur: 1.1, delay: dl, dash, uid: UID, eid: `e${i}` }));
    if (!dash) body.push(arrowHead(t.top[0], t.top[1], 0, 1));
  });
  body.push(cap(250, 80, '盒 = key 段（边标）', { size: 7.5 }));
  body.push(cap(250, 94, '单孩子路径合并（2.2 §3）', { size: 7.5 }));
  body.push(cap(258, 144, '锁住 lock_ref=1', { size: 7.5, color: 'var(--seal-deep)' }));
  body.push(cap(178, 216, '锁住 lock_ref=1', { size: 7.5, color: 'var(--seal-deep)' }));
  body.push(cap(90, 316, '已驱逐：LRU 最旧', { size: 7.5, anchor: 'middle' }));
  body.push(cap(170, 316, 'R2 在跑：锁住', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 420, y: 40, w: 264, h: 210, label: 'evict（L559）：最旧的叶子先走' }));
  body.push(cap(436, 76, '① 可驱逐叶子入堆（按最后访问时间）', { size: 8.5 }));
  body.push(cap(436, 94, '② 弹出最旧的 c → free_segment 还索引', { size: 8.5 }));
  body.push(cap(436, 112, '③ _delete_leaf(c)：索引归池，拓扑留下', { size: 8.5 }));
  body.push(cap(436, 130, '④ 父 [b] 还有孩子 [d] → 不是叶子，不入堆', { size: 8.5 }));
  body.push(cap(436, 148, '⑤ 父变成叶子且没锁 → 才入堆候选', { size: 8.5 }));
  body.push(callout(436, 162, 232, '命题 1：锁住的节点不会被驱逐', { h: 24, size: 9 }));
  body.push(cap(436, 204, 'inc_lock_ref 从叶一路锁到 root', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(436, 222, '只锁叶：祖先成可驱逐叶 → KV 索引悬空', { size: 8 }));

  body.push(zone({ x: 36, y: 330, w: 648, h: 84, label: 'match_prefix（L369）与 _split_node（L684）' }));
  body.push(cap(52, 366, 'R2 到达：匹配 [s,a,b,c] 前 3 token 后在 c/d 分歧 → 分裂压缩节点为 [s,a,b]+[c]：new_node.value = child.value[:split].clone()（只拷索引切片）', { size: 9 }));
  body.push(cap(52, 384, 'R3 到达：匹配 [s,a,b] 前 2 token 后在 b/e 分歧 → 分裂为 [s,a]+[b]；device_prefix_len = 2 = 2.2 式 (2) 的 δ，省 2Nδ + 2L·d_model·δ²（gallop + 二分）', { size: 9 }));
  body.push(cap(52, 402, 'insert 归还的是请求自算的重复段 [protected, prefix_len)：顺序命中归还 0，并发同前缀竞态才归还自算段', { size: 9 }));

  body.push(callout(36, 428, 648, 'RadixKey = token_ids + extra_key（LoRA / 命名空间）+ cache_salt：token 相同而 extra_key 不同，永不共享前缀', { h: 26, size: 9.5 }));
  body.push(cap(36, 474, 'page_aligned 把键长截到 page_size 整数倍：page=1 原样；page>1 的尾部损失与 b 对齐相同（2.2 §2）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 492, 'evicted = value is None：索引已归池、只剩拓扑；入叶集三条件：非 evicted、lock_ref=0、孩子全部已 evicted', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 506, body, { label: '压缩基数树：共享前缀合并成 s a 段，R2 把 s a b c 分裂成 s a b 与 c，R3 把 s a b 分裂成 s a 与 b 命中 2 token；LRU 堆逐最旧叶 c 驱逐索引归池，lock_ref 从叶到根保护正在跑的请求' }).svg();
}

/* ============================================================
 * 6.2 §2（block 0）— overlap 时序：结果处理延迟一拍（按同一时间比例）
 * ============================================================ */
function overlapTimeline() {
  const UID = 'i6e';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'overlap 时序：上一批的后处理 + 下一批的调度，填进本批 GPU 前向的时间里', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 42, '两行同一时间比例：5.13 ms = 150 px，1 ms = 29 px（c_cpu = 1 ms、t_gpu = 5.13 ms）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(52, 75, 'normal', { size: 9.5, weight: '650' }));
  [['forward(j−1) + sample', 140], ['forward(j) + sample', 319], ['forward(j+1) + sample', 498]].forEach(([t, x], i) => {
    body.push(cap(x + 75, 58, t, { size: 8, anchor: 'middle', mono: true }));
    body.push(`<rect class="dia-bar dia-bar-ink" x="${x}" y="62" width="150" height="18" rx="3"/>`);
    body.push(easePulse(`M ${x} 71 H ${x + 150}`, i * 0.6, 1.4));
  });
  [290, 469].forEach((x) => {
    body.push(`<rect x="${x}" y="62" width="29" height="18" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
    body.push(cap(x + 14, 96, 'GPU 空转', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 112, '每步空 c_s + c_p = 1 ms', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(304, 112, '1 ms', { size: 7.5, anchor: 'middle', mono: true }));
  body.push(cap(483, 112, '1 ms', { size: 7.5, anchor: 'middle', mono: true }));

  body.push(cap(52, 165, 'overlap', { size: 9.5, weight: '650' }));
  [['forward(j−1) + sample', 140], ['forward(j) + sample', 290], ['forward(j+1) + sample', 440]].forEach(([t, x]) => {
    body.push(cap(x + 75, 146, t, { size: 8, anchor: 'middle', mono: true }));
    body.push(`<rect class="dia-bar dia-bar-ink" x="${x}" y="152" width="150" height="18" rx="3"/>`);
  });
  body.push(easePulse('M 140 161 H 590', 0.3, 3));
  [['post(j−2)+sched(j)+等待', 140], ['post(j−1)+sched(j+1)+等待', 290], ['post(j)+sched(j+2)+等待', 440]].forEach(([t, x], i) => {
    body.push(card2(UID, x, 184, 150, 22, t, null, { g: 'cool', ts: 8 }));
  });
  body.push(cap(52, 220, 'CPU 卡 = 整拍窗口：工作 1 ms + sync 等待 4.13 ms', { size: 8, color: 'var(--ink-faint)' }));
  [290, 440].forEach((x, i) => {
    body.push(`<line x1="${x}" y1="148" x2="${x}" y2="210" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
    body.push(cap(x, 224, `launch fwd(j${i === 0 ? '' : '+1'})`, { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)', mono: true }));
  });
  body.push(callout(36, 236, 648, '零空闲条件：下一批的 launch 不晚于本批 GPU 跑完 —— 即 c_cpu ≤ t_gpu（命题 1）', { h: 26, size: 10 }));

  body.push(tile(UID, 36, 274, 208, 'normal 每步', '6.13 ms'));
  body.push(tile(UID, 256, 274, 208, 'overlap 每步', '5.13 ms', { g: 'warm' }));
  body.push(tile(UID, 476, 274, 208, '加速比 F（式 3）', '≈ 1.195', { g: 'warm', seal: true }));

  body.push(cap(36, 344, '零开销 = GPU 零空闲，不是 CPU 零等待：pop_and_process 先 sync copy_done，CPU 被钉到 GPU 节奏（等待 ≈ 4.13 ms）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 362, '例外：grammar 请求的 sample 延迟 launch；prefill 提前处理闸门保 TTFT —— 零开销是默认路径的论断', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 376, body, { label: 'overlap 时序对照：normal 循环 GPU 每两步之间空一段 CPU 时间，overlap 循环把上一批后处理与下一批调度填进 GPU 前向期间，GPU 连续零空闲；CPU 卡是整拍窗口，含 sync 等待' }).svg();
}

/* ============================================================
 * 6.2 §3（afterHeading）— FutureMap：GPU 到 GPU 的 token 中继
 * ============================================================ */
function futureMapRelay() {
  const UID = 'i6f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'FutureMap：token 值从 GPU 直接中继到 GPU，CPU 调度全程不碰 token 值', { size: 12.5, color: 'var(--ink-soft)' }));

  const P = (id, x, y, w, h) => ({ id, x, y, w, h, right: [x + w, y + h / 2], left: [x, y + h / 2], top: [x + w / 2, y], bottom: [x + w / 2, y + h] });
  const f1 = P('f1', 52, 60, 170, 44), s1 = P('s1', 52, 124, 170, 44), st = P('st', 52, 196, 170, 40);
  body.push(card2(UID, 52, 60, 170, 44, 'forward(j−1)', '读 buf[5] = t_{j−2}', { g: 'mid', ts: 10 }));
  body.push(card2(UID, 52, 124, 170, 44, 'sample(j−1)', '产出 t_{j−1}', { g: 'warm', ts: 10 }));
  body.push(card2(UID, 52, 196, 170, 40, 'stash scatter', 'buf[indices] = bonus_tokens', { g: 'warm', ts: 9.5, ss: 7 }));
  nodes.push(f1, s1, st);
  [[f1, s1, 0], [s1, st, 0.4]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.1, delay: dl, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });
  body.push(cap(137, 252, '写端：一次 scatter，不回 host', { size: 8, anchor: 'middle' }));

  body.push(zone({ x: 250, y: 140, w: 220, h: 130, label: 'FutureMap（overlap_utils L309）' }));
  body.push(cap(360, 176, 'output_tokens_buf · int64', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(360, 196, 'slot 0 = padding 假行的镜像', { size: 8, anchor: 'middle' }));
  body.push(`<rect x="266" y="204" width="188" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.2"/>`);
  body.push(cap(360, 221, '[5] = t_{j−1}', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(360, 252, 'new_seq_lens_buf ← publish', { size: 8, anchor: 'middle' }));

  const sc = P('sc', 490, 60, 194, 44), ga = P('ga', 490, 124, 194, 44), f2 = P('f2', 490, 196, 194, 44);
  body.push(card2(UID, 490, 60, 194, 44, 'CPU 调度批 j', 'seq_lens + 1，不读 token 值', { g: 'cool', ts: 10 }));
  body.push(card2(UID, 490, 124, 194, 44, 'resolve_forward_inputs', 'decode：buf[req_pool_indices] gather', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 490, 196, 194, 44, 'forward(j)', 'input_ids = t_{j−1}', { g: 'mid', ts: 10 }));
  nodes.push(sc, ga, f2);
  body.push(edge(sc, ga, { nodes, portFrom: sc.bottom, portTo: ga.top, dash: true, arrow: false, uid: UID, eid: 'm1' }));
  body.push(cap(600, 116, '只喂 metadata', { size: 7.5 }));
  body.push(edge(ga, f2, { nodes, portFrom: ga.bottom, portTo: f2.top, pulse: true, dur: 1.1, delay: 1.6, uid: UID, eid: 'm2' }));
  body.push(arrowHead(f2.top[0], f2.top[1], 0, 1));
  body.push(cap(587, 252, 'publish(seq_lens + 1) → new_seq_lens_buf', { size: 8, anchor: 'middle' }));

  body.push(edge(st, [266, 217], { nodes, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'w' }));
  body.push(arrowHead(266, 217, 1, 0));
  body.push(edge([454, 217], ga, { nodes, portTo: ga.left, pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'r' }));
  body.push(arrowHead(ga.left[0], ga.left[1], 1, 0));
  body.push(cap(472, 120, 'gather', { size: 7.5, anchor: 'middle', mono: true }));

  body.push(zone({ x: 36, y: 290, w: 648, h: 70, label: 'resolve 正确性四要件（命题 2）' }));
  body.push(cap(52, 326, '流序：stash(j−1) 与 gather(j) 同在 forward_stream 按提交序执行；wait_stream 把 metadata 写定序在 gather 前', { size: 9 }));
  body.push(cap(52, 344, 'WAR barrier：schedule_stream 的写（释放 / 重分配 KV 行）挡在 forward 共享读之后 · slot 0 三处一致 · grammar CPU 顺序', { size: 9 }));

  body.push(callout(36, 374, 648, '数据依赖分类：seq_lens 数据无关（CPU 提前 +1）；token 值与 accept 长度数据有关（GPU 中继 / publish event 解析）', { h: 26, size: 9.5 }));
  body.push(cap(36, 420, 'MIXED 批：prefill 部分走 pinned CPU staging H2D，decode 部分走 buf gather，cat 成 input_ids —— 两条来源在 forward 入口汇合', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 438, '投机 v2：accept 长度走 publish → resolve_seq_lens_cpu，私有 D2H 流 wait publish_ready event —— 不同步 schedule_stream', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 452, body, { label: 'FutureMap 中继：上一拍 sample 产出经 stash scatter 写入请求槽位，下一拍 forward 入口 gather 同槽位作输入，CPU 调度只消费序列长等数据无关量' }).svg();
}

/* ============================================================
 * 6.3 §1（block 0）— 同一个 world 两套划分：attention DP × MoE EP
 * ============================================================ */
function dpDualGroup() {
  const UID = 'i6g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '同一个 world 两套划分：attention 逐卡独立，MoE 共享一个 EP 组', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 42, 'tp_size = 8（world）· attn_dp_size = 8 · ep_size = 8 → attn_tp_size = 8//8//1 = 1', { size: 8.5, color: 'var(--ink-faint)', mono: true }));

  body.push(cap(360, 66, 'attention 族：8 个独立组，各持 B/8 请求', { size: 9, anchor: 'middle' }));
  const ranks = [0, 1, 2, 3, 4, 5, 6, 7].map((i) => {
    const x = 52 + i * 80;
    body.push(`<rect x="${x - 3}" y="74" width="78" height="56" rx="10" fill="none" stroke="rgb(24 27 32 / 0.28)" stroke-width="1.1" stroke-dasharray="5 6"/>`);
    body.push(card2(UID, x, 80, 72, 44, `r${i}`, 'B/8 请求', { g: 'cool', ts: 11, ss: 7.5 }));
    const n = { id: `r${i}`, x, y: 80, w: 72, h: 44, right: [x + 72, 102], left: [x, 102], top: [x + 36, 80], bottom: [x + 36, 124] };
    nodes.push(n);
    return n;
  });
  body.push(`<rect x="48" y="140" width="652" height="40" rx="12" fill="rgb(168 50 40 / 0.03)" stroke="rgb(168 50 40 / 0.4)" stroke-width="1.1" stroke-dasharray="5 6"/>`);
  body.push(cap(360, 164, 'MoE 族：1 个 EP 组铺满 8 卡 —— expert 切 8 份（ep_size = 8）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  ranks.forEach((r, i) => {
    body.push(edge(r, [r.top[0], 140], { nodes, portFrom: r.bottom, pulse: true, dur: 1, delay: 0.2 + i * 0.12, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(r.top[0], 140, 0, 1));
  });

  const P = (id, x, w) => ({ id, x, y: 206, w, h: 44, right: [x + w, 228], left: [x, 228], top: [x + w / 2, 206], bottom: [x + w / 2, 250] });
  const ao = P('ao', 52, 140), di = P('di', 230, 150), mo = P('mo', 418, 120), co = P('co', 576, 108);
  body.push(card2(UID, 52, 206, 140, 44, 'attention 输出', '逐 DP rank 本地', { g: 'cool', ts: 10 }));
  body.push(card2(UID, 230, 206, 150, 44, 'dispatch', 'EP all-to-all（3.3）', { g: 'warm', ts: 10 }));
  body.push(card2(UID, 418, 206, 120, 44, 'MoE 计算', 'expert 本地', { g: 'mid', ts: 10 }));
  body.push(card2(UID, 576, 206, 108, 44, 'combine', '回各 DP rank', { g: 'warm', ts: 10 }));
  nodes.push(ao, di, mo, co);
  [[ao, di, 1.2], [di, mo, 1.5], [mo, co, 1.8]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.1, delay: dl, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  body.push(cap(52, 282, '每 rank KV 驻留 M_rank = κL·T·B/d（式 3；MLA κL = 70272 B · T = 4096 · B = 64）', { size: 9.5 }));
  body.push(cap(52, 307, 'd=1', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="110" y="296" width="515" height="14" rx="3"/>`);
  body.push(cap(632, 307, '17.16 GiB', { mono: true, size: 8.5 }));
  body.push(cap(52, 333, 'd=8', { mono: true, size: 9 }));
  body.push(propBar(110, 322, 515, 14, 2.14 / 17.16, 'seal', 0.4));
  body.push(cap(182, 333, '2.14 GiB/rank —— 同一全局 batch，驻留降到 1/8，腾出 HBM 换更大 batch', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(110, 352, '条长按字节真比例（17.16 : 2.14 = 8 : 1）；blog 实测 8×H100 decode 吞吐 1.9×', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 366, 648, 'tp_size 是 world size，不是 attention 的 TP 度；enable_dp_attention 是派生报告值（attn_dp_size > 1），不是配置字段', { h: 26, size: 9.5 }));
  body.push(cap(36, 412, 'IDLE 批：无序列的 rank 陪跑 MoE 前后的 collective（all-gather / redistribute）—— 是 DP 组同步的占位，不是空转浪费', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 426, body, { label: 'DP attention 双族划分：八个 rank 各成一个 attention 组持八分之一请求，MoE 侧一个 EP 组铺满全 world，dispatch 与 combine 走 all-to-all，每 rank KV 驻留降八倍' }).svg();
}

/* ============================================================
 * 6.3 §4（block 1）— PD bootstrap：控制面撮合 + 数据面 RDMA 直写
 * ============================================================ */
function pdBootstrap() {
  const UID = 'i6h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'PD bootstrap：控制面按 room 撮合端点，KV 数据面点对点 RDMA 直写', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(card2(UID, 52, 44, 150, 44, 'prefill 实例', 'sender（BaseKVSender L191）', { g: 'warm', ts: 10.5, ss: 7 }));
  body.push(card2(UID, 285, 44, 150, 44, 'bootstrap server', '纯控制面 · 不做 I/O', { g: 'cool', ts: 10.5, ss: 7 }));
  body.push(card2(UID, 518, 44, 166, 44, 'decode 实例', 'receiver（BaseKVReceiver L266）', { g: 'mid', ts: 10.5, ss: 7 }));
  body.push(`<line x1="262" y1="96" x2="262" y2="340" stroke="var(--rule)" stroke-width="1" stroke-dasharray="4 5"/>`);
  body.push(`<line x1="496" y1="96" x2="496" y2="340" stroke="var(--rule)" stroke-width="1" stroke-dasharray="4 5"/>`);

  const msg = (x1, x2, y, lab, seal = false, dl = 0) => {
    const d = `M ${x1} ${y} H ${x2}`;
    body.push(`<path class="${seal ? 'dia-edge strong' : 'dia-edge'}" d="${d}"${seal ? ' style="stroke:var(--seal);stroke-width:2"' : ''}/>`);
    body.push(easePulse(d, dl, 1.4));
    body.push(arrowHead(x2, y, x2 > x1 ? 1 : -1, 0));
    body.push(cap((x1 + x2) / 2, y - 6, lab, { size: 8, anchor: 'middle', color: seal ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  };
  msg(202, 285, 100, '① register(room)', false, 0);
  msg(518, 435, 124, '② query(room)', false, 0.3);
  msg(435, 518, 148, '③ 撮合：room → 端点', false, 0.6);
  body.push(cap(601, 172, '④ 预分配 KV 槽 + metadata buf', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  msg(518, 202, 196, '⑤ send_metadata（目的索引 kv_indices）', false, 0.9);
  msg(202, 518, 228, '⑥ chunk 0 forward → send_kvcache ═ RDMA 直写', true, 1.2);
  msg(202, 518, 256, '⑦ chunk 1 …（chunk 流水，见下图）', true, 1.6);
  msg(202, 518, 284, '⑧ 末 chunk + aux（首输出 token 元数据）', true, 2.0);
  body.push(cap(601, 308, '⑨ poll：Transferring → Success', { size: 8, anchor: 'middle' }));
  body.push(cap(127, 308, 'poll Success → 释放 KV', { size: 8, anchor: 'middle' }));
  body.push(cap(601, 330, '⑩ PREBUILT → DECODE（不进 forward）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(callout(120, 344, 480, 'KV 数据面不经 bootstrap server：RDMA 直接写到预分配好的目的槽位', { h: 24, size: 9 }));

  body.push(cap(52, 392, 'KVPoll 五态（base/conn.py L142）：正常路径四态链 + Failed 中止汇', { size: 9 }));
  [['Bootstrapping', 52, 104], ['WaitingForInput', 172, 116], ['Transferring', 304, 96], ['Success', 416, 70]].forEach(([t, x, w], i) => {
    const g = i === 3 ? 'warm' : 'mid';
    body.push(gradCard(UID, g, x, 400, w, 26, STROKE[g], 6));
    body.push(cap(x + w / 2, 417, t, { mono: true, size: 8, anchor: 'middle', color: i === 3 ? 'var(--seal-deep)' : 'var(--ink)' }));
    if (i < 3) body.push(arrowHead(x + w + 6, 413, 1, 0));
  });
  // Failed 是 abort 汇：各态底沿虚线汇入母线，单箭头指入 Failed；无出向转移
  body.push(gradCard(UID, 'cool', 240, 452, 70, 26, STROKE.cool, 6));
  body.push(cap(275, 469, 'Failed', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink)' }));
  [104, 230, 352, 451].forEach((x) => {
    body.push(`<path class="dia-edge dash" d="M ${x} 426 V 440"/>`);
  });
  body.push(`<path class="dia-edge dash" d="M 104 440 H 451"/>`);
  body.push(`<path class="dia-edge dash" d="M 275 440 V 452"/>`);
  body.push(arrowHead(275, 452, 0, 1));
  body.push(cap(322, 469, 'Failed 从任意状态可达（abort / 超时），是汇不是源', { size: 8 }));

  body.push(callout(36, 492, 648, '准入不变式：inflight + allocatable ≥ 每条 inflight 请求的最大 input+output —— transfer queue 已持 KV 页，不可 retract', { h: 26, size: 9.5 }));
  body.push(cap(36, 538, '第一个输出 token 已在 prefill 侧采样，id / logprobs 经 aux 传来；decode 第一次真实 forward 已是第二个 token 的 DECODE 步', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 556, 'publish_pending_metadata：对 ready 标志 all-reduce MIN —— 全 rank 一起发布或都不发布，abort 不留半等待（decode.py L3614）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 570, body, { label: 'PD bootstrap 时序：sender 注册 room、receiver 查询撮合，decode 预分配槽位并发目的索引，prefill 逐 chunk RDMA 直写，poll 成功后 prefill 释放 KV、decode 以 PREBUILT 进 DECODE；KVPoll 正常路径四态链，Failed 为任意态可达的中止汇' }).svg();
}

/* ============================================================
 * 6.3 §4（block 2）— chunk 流水：传输藏进下一 chunk 的计算
 * ============================================================ */
function chunkPipeline() {
  const UID = 'i6i';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'chunk 流水：每个 chunk 的 KV 传输，藏进下一个 chunk 的前向计算里', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 42, 'T = 32768 · c_chunk = 8192 → 4 chunk × 549 MiB；前向条示意、非同一比例：prefill 是 compute-bound（6.2 §4），11.5 ms 传输 ≪ 单 chunk 前向，传输条加宽才可见', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(52, 81, 'prefill SM', { size: 9 }));
  body.push(cap(52, 111, 'RDMA NIC', { size: 9 }));
  body.push(cap(52, 147, 'decode 侧', { size: 9 }));
  for (let i = 0; i < 4; i++) {
    const x = 140 + i * 100;
    body.push(cap(x + 50, 62, `chunk ${i} fwd`, { size: 8, anchor: 'middle', mono: true }));
    body.push(`<rect class="dia-bar dia-bar-ink" x="${x}" y="68" width="100" height="18" rx="3"/>`);
    body.push(cap(x + 104, 128, `chunk ${i} KV`, { size: 8, anchor: 'middle', mono: true }));
    body.push(`<g class="sig-bar" style="--i:${(0.2 + i * 0.3).toFixed(1)}"><rect class="dia-bar dia-bar-warm" x="${x + 100}" y="98" width="8" height="18" rx="3"/></g>`);
    body.push(`<line x1="${x + 100}" y1="64" x2="${x + 100}" y2="118" stroke="var(--seal)" stroke-width="1" stroke-dasharray="3 3"/>`);
  }
  body.push(easePulse('M 140 77 H 540', 0, 2.6));
  body.push(`<rect class="dia-bar dia-bar-seal" x="140" y="138" width="40" height="14" rx="3"/>`);
  body.push(cap(160, 134, 'prealloc', { size: 7.5, anchor: 'middle', mono: true }));
  body.push(`<path class="dia-edge dash" d="M 180 145 H 640"/>`);
  body.push(arrowHead(640, 145, 1, 0));
  body.push(cap(648, 149, 'Success → DECODE', { size: 8 }));
  body.push(callout(90, 168, 540, '每 chunk 549 MiB @ 50 GB/s = 11.5 ms，藏进下一 chunk 的 forward；暴露的只有末 chunk + aux + poll 间隔', { h: 26, size: 9.5 }));

  body.push(tile(UID, 36, 208, 208, '总字节（命题 2：与 chunk 数无关）', '4 × 549 MiB = 2.14 GiB', { vsize: 11 }));
  body.push(tile(UID, 256, 208, 208, 'decode 命中 8192 后只发 24576', '≈ 1.61 GiB', { g: 'warm', vsize: 12 }));
  body.push(tile(UID, 476, 208, 208, '传输时间（式 5）', '34.5 ms / 276 ms', { g: 'warm', vsize: 12, seal: true }));
  body.push(cap(36, 276, '34.5 ms @ 50 GB/s（整条 400 Gbps）；276 ms @ 6.25 GB/s（8 GPU 共享后的每卡份额）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 292, 648, '早发陷阱：overlap 下上一步 forward 可能还在写前缀页 —— forward_stream record event，transfer worker 等 event 再 RDMA read', { h: 26, size: 9.5 }));
  body.push(cap(36, 338, '页粒度：b=64 → 512 页 × 61 层 = 31232 个描述符（细粒度拷贝坑）；mooncake 用 group_concurrent_contiguous 把连续页聚成大块', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 356, '兜底：末 chunk checksum 覆盖发送范围；P/D 的 TP 宽度不一致时 should_verify_kv_checksum=False（跳过而非误报）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 370, body, { label: 'chunk 流水时序（前向条示意、非同一比例）：prefill 逐 chunk 前向，RDMA 网卡错一拍发送各 chunk KV，传输远短于前向、藏进下一 chunk 计算，decode 预分配后 poll 成功进 DECODE' }).svg();
}

/* ============================================================
 * 6.1 §2（afterHeading）— 原语返回描述对象，fork 复制文本不复制 KV
 * ============================================================ */
function frontendPrimitives() {
  const UID = 'i6j';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '原语返回描述对象，执行在异步流上：fork 复制文本，KV 复用留给后端', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 280, h: 150, label: '前端：程序状态怎么变' }));
  body.push(card2(UID, 52, 66, 248, 40, 's += context + gen("name")', '返回 SglGen 描述对象，不立即执行', { g: 'warm', ts: 9.5 }));
  body.push(card2(UID, 52, 116, 248, 40, 'fork(size = 3)', '逐字复制 prompt 文本，不复制 KV', { g: 'cool', ts: 9.5 }));
  body.push(cap(176, 180, '取结果 s["name"] 才阻塞等待', { size: 8.5, anchor: 'middle' }));

  body.push(zone({ x: 380, y: 40, w: 304, h: 150, label: '后端：基数树自动命中' }));
  body.push(card2(UID, 396, 66, 272, 40, '第一次 gen 留下 KV', 'context 1000 + name 20 = 1020 token', { g: 'mid', ts: 9.5 }));
  body.push(card2(UID, 396, 116, 272, 40, '第二次 gen 命中前 1020 token', '只有 "job:" 几个 token 走 prefill', { g: 'warm', ts: 9.5 }));
  body.push(edge([532, 106], [532, 116], { pulse: true, dur: 1, delay: 0.5, uid: UID, eid: 'h1' }));
  body.push(arrowHead(532, 116, 0, 1));

  body.push(edge([316, 96], [380, 96], { pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 'p1' }));
  body.push(arrowHead(380, 96, 1, 0));
  body.push(cap(348, 88, '完整 prompt', { size: 8, anchor: 'middle' }));

  body.push(callout(36, 204, 648, 'Frontend Hint：fork 时前端先把公共前缀发过去插进树，再发各副本的剩余 prompt', { h: 26, size: 10 }));
  body.push(tile(UID, 36, 244, 208, '第二次 gen 的 prompt 命中', '1020 token'));
  body.push(tile(UID, 256, 244, 208, '需要重算的只剩', '"job:" 几个 token', { vsize: 11.5 }));
  body.push(tile(UID, 476, 244, 208, '线性项省下（2.2 命题 2）', '≈ 15.3 TFLOP', { g: 'warm', seal: true }));
  body.push(cap(36, 314, '论文 §5 的 character description 例：context 1000 token、name 输出 20 token；节省 = 2Nδ + 2L·d_model·δ²', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 332, body, { label: '前端原语返回描述对象交异步流执行，fork 逐字复制 prompt 文本；后端基数树让第二次生成命中前一千零二十个 token，只重算 job 冒号几个 token' }).svg();
}

/* ============================================================
 * 6.1 §6（afterHeading）— compressed FSM：确定串一次 forward 写完
 * ============================================================ */
function compressedFsm() {
  const UID = 'i6k';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '确定的一段 JSON 键名，何必一个 token 跑一次前向', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(52, 77, '逐 token', { size: 9.5, weight: '650' }));
  for (let i = 0; i < 6; i++) {
    const x = 140 + i * 62;
    body.push(gradCard(UID, 'cool', x, 62, 54, 24, STROKE.cool, 6));
    body.push(cap(x + 27, 78, `fwd ${i + 1}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(528, 78, '6 次 forward', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(52, 129, 'jump forward', { size: 9.5, weight: '650' }));
  body.push(gradCard(UID, 'warm', 140, 114, 54, 24, 'var(--seal)', 6));
  body.push(cap(167, 130, 'fwd 1', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect x="202" y="114" width="310" height="24" rx="6" fill="none" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="4 4"/>`);
  body.push(cap(357, 130, '压缩边上的确定串直接写出，跳过 5 次 forward', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(528, 130, 'retokenize 保对齐', { size: 8.5 }));

  body.push(callout(36, 156, 648, '省 5 次 forward × 5.13 ms ≈ 25.7 ms（教学折算，B = 8 的批内步时；这里只数 forward 次数）', { h: 26, size: 10 }));

  body.push(zone({ x: 36, y: 198, w: 648, h: 96, label: '论文机制四步（§4 + Appendix B）' }));
  body.push(card2(UID, 52, 226, 148, 52, '字符级 FSM', '建在字符 / 串上，不是 token', { g: 'mid', ts: 9.5, ss: 6.8 }));
  body.push(card2(UID, 212, 226, 148, 52, 'singular 边合并', '唯一后继的边压成一条', { g: 'mid', ts: 9.5, ss: 6.8 }));
  body.push(card2(UID, 372, 226, 148, 52, 'Jump Forward', '确定串一次 forward 完成', { g: 'warm', ts: 9.5, ss: 6.8 }));
  body.push(card2(UID, 532, 226, 148, 52, 'retokenize', '用原 tokenizer 重新切', { g: 'mid', ts: 9.5, ss: 6.8 }));
  [[200, 212], [360, 372], [520, 532]].forEach(([a, b], i) => {
    body.push(edge([a, 252], [b, 252], { pulse: true, dur: 1, delay: 0.3 + i * 0.3, uid: UID, eid: `s${i}` }));
    body.push(arrowHead(b, 252, 1, 0));
  });

  body.push(callout(36, 308, 648, '当前默认 XGrammar 走 mask 路线、没有 jump；jump-forward 只剩 inkling2 的 stub（L229 返回 None）', { h: 26, size: 9.5 }));
  body.push(cap(36, 354, '论文自认的开放问题：压缩边让模型看不见完整选项集合，概率分布偏斜（把 choices 放进 prompt 也不解决）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 372, body, { label: '压缩状态机：逐 token 要六次前向，合并确定边后一次前向写完确定串再重新切词；当前默认后端走掩码路线没有跳跃' }).svg();
}

/* ============================================================
 * 6.1 §7（afterHeading）— 调用级投机：多生成一段，后续调用免发
 * ============================================================ */
function apiSpeculation() {
  const UID = 'i6l';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '调用级投机：第一次调用多生成一段，后续调用匹配上就免发', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(52, 82, 'naive 三次调用', { size: 9.5, weight: '650' }));
  [['call 1', 'context + 模板'], ['call 2', 'context + 字段 1 回填'], ['call 3', 'context + 字段 1、2 回填']].forEach(([t, s], i) => {
    body.push(card2(UID, 170 + i * 172, 62, 156, 44, t, s, { g: 'cool', ts: 10, ss: 7 }));
  });

  body.push(cap(52, 142, '投机一次调用', { size: 9.5, weight: '650' }));
  body.push(card2(UID, 170, 122, 328, 44, 'call 1：忽略 stop，续生成 ≤ 128 token', 'interpreter 留额外输出，与后续期望前缀匹配', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 514, 122, 170, 44, 'call 2 / call 3 免发', '匹配成功 → 直接复用额外输出', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(edge([498, 144], [514, 144], { pulse: true, dur: 1, delay: 0.6, uid: UID, eid: 'a1' }));
  body.push(arrowHead(514, 144, 1, 0));

  body.push(cap(52, 201, 'naive', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="110" y="190" width="515" height="14" rx="3"/>`);
  body.push(cap(632, 201, '3060 token', { mono: true, size: 8.5 }));
  body.push(cap(52, 227, '投机', { mono: true, size: 9 }));
  body.push(propBar(110, 216, 515, 14, 1002 / 3060, 'seal', 0.4));
  body.push(cap(287, 227, '1002 token —— input 费比值 ≈ 3.05×（论文 ~3×）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(110, 248, '条长按 input token 数真比例（3060 : 1002）；只计 input 费，output 费两种方案相近', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 264, 648, '匹配失败就正常重发，重试上限 spec_max_num_tries = 3；few-shot 下匹配准确率高是省钱前提', { h: 26, size: 9.5 }));
  body.push(cap(36, 310, '与 token 级投机解码（4.4 / 4.5）不同：这里省的是调用次数与 input 费，没有 draft-verify 的分布保持义务', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 328, body, { label: '调用级投机：朴素三次调用共三千零六十个输入 token，投机一次调用只发一千零二个，匹配成功后续调用免发，失败最多重试三次' }).svg();
}

/* ============================================================
 * 6.1 §8（afterHeading）— 三条轴对照：进程边界 / 命中粒度 / 通道选型
 * ============================================================ */
function engineAxes() {
  const UID = 'i6m';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '机制两边都有，差别在组织粒度：进程边界、命中粒度、通道选型', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(250, 52, 'SGLang（本章）', { size: 10, anchor: 'middle', weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(547, 52, 'vLLM V1（5.1 / 5.2）', { size: 10, anchor: 'middle', weight: '650', color: 'var(--ink-soft)' }));

  const rows = [
    ['调度', 64, '调度与执行同进程', 'Scheduler + TpModelWorker 一个进程', '省一次 IPC；scheduler 兼做 GPU launch',
      'EngineCore 独立进程', 'Scheduler 与 worker 分进程', 'tokenize / 流式全部外置重叠'],
    ['KV', 144, 'token 级 radix 命中', 'page = 1 可配 + 两级池', 'LRU 叶优先 + lock_ref 保护',
      'block hash 链', 'b = 64 默认（2.1 §3）', 'FreeKVCacheBlockQueue LRU + ref_cnt'],
    ['IPC', 224, 'ZMQ 管理面 + 同进程调用', '三进程链，msgspec 载荷', 'scheduler ↔ worker 直接调用',
      'ZMQ 管理面 + 共享内存', 'frontend ↔ EngineCore 走 msgpack', 'executor ↔ worker 走 shm 环'],
  ];
  rows.forEach(([lab, y, t1, a1, b1, t2, a2, b2], i) => {
    body.push(cap(52, y + 36, lab, { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
    body.push(card3(UID, 110, y, 280, 64, t1, a1, b1, { g: i === 0 ? 'warm' : 'panel', mono: false, ts: 10, ss: 7.2 }));
    body.push(card3(UID, 410, y, 274, 64, t2, a2, b2, { g: 'cool', mono: false, ts: 10, ss: 7.2 }));
  });

  body.push(callout(36, 304, 648, '进程拓扑决定通道选型，不是偏好问题：每步高频小消息走共享内存，同进程直接调用最省', { h: 26, size: 10 }));
  body.push(cap(36, 350, '选型：结构化多调用 / fork 密集 / 前缀细碎复用 → SGLang 协同设计占优；模型生态与硬件覆盖广度 → vLLM 占优（9.2 展开）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 368, body, { label: '两个引擎三条轴对照：调度看进程边界画在哪，KV 看命中粒度与查找结构，IPC 看进程拓扑决定的通道选型' }).svg();
}

/* ============================================================
 * 6.2 §1（afterHeading）— 一个 decode 步拆开：CPU 1 ms vs GPU 5.13 ms
 * ============================================================ */
function cpuBubble() {
  const UID = 'i6n';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '一个 decode 步拆开看：GPU 只跑 5.13 ms，CPU 的活一件不少', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(52, 81, '一步', { size: 9.5, weight: '650' }));
  body.push(cap(152, 56, 'CPU 1 ms', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect x="110" y="62" width="84" height="26" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="3 3"/>`);
  body.push(cap(409, 56, 'GPU forward + sample 5.13 ms', { size: 8, anchor: 'middle' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="194" y="62" width="431" height="26" rx="3"/>`);
  body.push(easePulse('M 194 75 H 625', 0.3, 2.2));
  body.push(cap(110, 106, '条长按时间真比例：6.13 ms = 515 px（1 ms ≈ 84 px）；CPU 段 GPU 无 kernel 可跑 = bubble', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(tile(UID, 36, 122, 208, 'GPU 利用率（c_cpu = 1 ms）', '83.7%'));
  body.push(tile(UID, 256, 122, 208, '极端：c_cpu = t_gpu', '50.0%', { g: 'warm', seal: true }));
  body.push(tile(UID, 476, 122, 208, 'blog 的判断', '至多一半时间在 CPU', { vsize: 10.5 }));

  body.push(zone({ x: 36, y: 186, w: 648, h: 100, label: 'CPU 每步要做的四件事（scheduler.py）' }));
  body.push(card2(UID, 52, 214, 148, 52, 'ingest_requests', 'L2369 收请求进 waiting', { g: 'cool', ts: 9, ss: 6.8 }));
  body.push(card2(UID, 212, 214, 148, 52, 'get_next_batch_to_run', 'L4386 匹配 + 准入 + 分配', { g: 'cool', ts: 8.2, ss: 6.8 }));
  body.push(card2(UID, 372, 214, 148, 52, 'run_batch 的 CPU 段', 'L5488 metadata + 采样参数', { g: 'cool', ts: 9, ss: 6.8 }));
  body.push(card2(UID, 532, 214, 148, 52, 'process_batch_result', 'L5957 追加 token / 释放 KV', { g: 'cool', ts: 8.6, ss: 6.8 }));

  body.push(callout(36, 300, 648, 'radix cache 的 match_prefix / insert / evict 全在这条 CPU 路径上：队列长时 O(T) 匹配 × 请求数', { h: 26, size: 9.5 }));

  return scene(720, 340, body, { label: '一个 decode 步的时间构成：CPU 一毫秒与 GPU 五点一三毫秒串行，GPU 利用率八成三；CPU 每步做收请求、组批、准备 metadata、处理结果四件事' }).svg();
}

/* ============================================================
 * 6.2 §4（afterHeading）— 加速比 F 的天花板：2× 只在临界点取到
 * ============================================================ */
function speedupBound() {
  const UID = 'i6o';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '加速比 F 随 CPU 开销怎么变：天花板 2×，只在临界点取到', { size: 12.5, color: 'var(--ink-soft)' }));

  const rows = [[0.5, 1.097, '是'], [1, 1.195, '是'], [3, 1.585, '是'], [5.13, 2.000, '是（临界）'], [8, 1.641, '否']];
  body.push(`<line x1="530" y1="56" x2="530" y2="234" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="4 4"/>`);
  body.push(cap(530, 50, '上界 2×', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  rows.forEach(([c, F, hide], i) => {
    const y = 64 + i * 36;
    const w = (F / 2) * 360;
    body.push(cap(52, y + 12, `c_cpu = ${c} ms`, { mono: true, size: 8.5 }));
    body.push(i === 3
      ? `<rect class="dia-bar dia-bar-seal" x="170" y="${y}" width="${w.toFixed(1)}" height="16" rx="3"/>`
      : propBar(170, y, 360, 16, F / 2, i === 4 ? 'soft' : 'warm', 0.2 + i * 0.25));
    body.push(cap(178 + w, y + 12, `F = ${F.toFixed(3)}`, { mono: true, size: 8.5, color: i === 3 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(610, y + 12, hide === '否' ? 'CPU 超重' : '完全隐藏', { size: 8, color: hide === '否' ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(cap(170, 252, '条长按 F 真比例（满格 = 2.000）；t_gpu = 5.13 ms 固定，normal GPU 利用率见 §4 表', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 268, 648, 'c_cpu ≤ t_gpu 时 F = 1 + c_cpu/t_gpu ≤ 2；CPU 超重（8 ms）后瓶颈回到 CPU，F 反而掉到 1.641', { h: 26, size: 9.5 }));
  body.push(tile(UID, 36, 308, 316, '临界点 c_cpu = t_gpu = 5.13 ms', 'F = 2.000（利用率 50%）', { g: 'warm', vsize: 11.5, seal: true }));
  body.push(tile(UID, 368, 308, 316, 'blog 实测（v0.4 vs v0.3）', '1.1× 吞吐 / 1.3× vs SOTA', { vsize: 11.5 }));

  return scene(720, 372, body, { label: '加速比随 CPU 开销变化的五档真比例条：临界点取到上界两倍，CPU 超重后加速比回落，实测落在开销最小的一档附近' }).svg();
}

/* ============================================================
 * 6.2 §5（afterHeading）— 两条流的分工：同流提交序 × WAR 栅栏
 * ============================================================ */
function warBarrier() {
  const UID = 'i6p';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '两条流各管什么：token 值靠同流提交序，共享池的读写靠 WAR 栅栏', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 84, label: 'forward_stream（GPU 前向流）' }));
  [['sample(j−1)', '产出 token', 52], ['stash(j−1)', '写 buf[i]', 208], ['gather(j)', '读 buf[i]', 364], ['forward(j)', '消费 token', 520]].forEach(([t, s, x], i) => {
    body.push(card2(UID, x, 72, 140, 40, t, s, { g: i === 1 ? 'warm' : 'mid', ts: 9.5, ss: 7 }));
    if (i < 3) {
      body.push(edge([x + 140, 92], [x + 156, 92], { pulse: true, dur: 1, delay: i * 0.35, uid: UID, eid: `f${i}` }));
      body.push(arrowHead(x + 156, 92, 1, 0));
    }
  });

  body.push(zone({ x: 36, y: 176, w: 648, h: 84, label: 'schedule_stream（CPU 调度流）' }));
  body.push(card2(UID, 52, 204, 200, 40, 'metadata 写', 'seq_lens / out_cache_loc 准备', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 364, 204, 200, 40, '释放 + 重分配 KV 行', 'post-process(j−1) + sched(j+1)', { g: 'cool', ts: 9.5, ss: 7 }));

  const wa = 'M 252 224 H 300 V 152 H 434 V 112';
  body.push(`<path class="dia-edge dash" d="${wa}"/>`);
  body.push(easePulse(wa, 0.5, 2));
  body.push(arrowHead(434, 112, 0, -1));
  body.push(cap(367, 146, 'wait_stream：metadata 先写完', { size: 8, anchor: 'middle' }));

  const wb = 'M 590 112 V 164 H 464 V 204';
  body.push(`<path class="dia-edge strong" d="${wb}" style="stroke:var(--seal)"/>`);
  body.push(easePulse(wb, 1.2, 2));
  body.push(arrowHead(464, 204, 0, 1));
  body.push(cap(600, 152, 'shared_read_done_event', { size: 8, anchor: 'start', mono: true, color: 'var(--seal-deep)' }));

  body.push(callout(36, 274, 648, '没有 WAR 栅栏：forward(j) 还在读池行，调度已把行重分配给新请求 → 读到别人的索引，输出静默错', { h: 26, size: 9.5 }));

  body.push(zone({ x: 36, y: 308, w: 648, h: 76, label: '四个要件缺一不可（命题 2）' }));
  body.push(card2(UID, 52, 336, 148, 44, '同流提交序', 'stash 先于 gather', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 212, 336, 148, 44, 'WAR barrier', '写挡在共享读之后', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 372, 336, 148, 44, 'slot 0 镜像', '假行读写不污染', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 532, 336, 148, 44, 'grammar 顺序', 'mask 用推进后的 FSM', { g: 'mid', ts: 9.5, ss: 7 }));

  return scene(720, 402, body, { label: '两条 CUDA 流的分工：前向流上采样、写入、读取、前向按提交序执行；调度流的 metadata 写由 wait_stream 定序在读取前，释放与重分配由 WAR 事件挡在共享读之后' }).svg();
}

/* ============================================================
 * 6.2 §6（afterHeading）— 准入三件事：匹配封顶 / 前缀去重 / 预留余量
 * ============================================================ */
function admissionDedup() {
  const UID = 'i6q';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '准入三件事：匹配开销封顶、重复前缀去重、给未来 decode 留余量', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 316, h: 130, label: 'bounded LPM（窗口 64）' }));
  for (let i = 0; i < 9; i++) {
    const x = 52 + i * 32;
    const inWin = i < 3;
    body.push(`<rect x="${x}" y="76" width="26" height="22" rx="5" fill="${inWin ? 'var(--seal-wash)' : 'var(--paper-raised)'}" stroke="${inWin ? 'var(--seal)' : 'var(--rule)'}" stroke-width="1.1"${inWin ? '' : ' stroke-dasharray="2 3"'}/>`);
  }
  body.push(cap(52, 118, '队首 64 个窗口内做前缀匹配', { size: 8.5 }));
  body.push(cap(52, 136, '窗口外按 FCFS 刷新 —— 给 O(T) × 队列长封顶', { size: 8.5 }));
  body.push(cap(52, 156, '（格子是示意，不代表 64 个请求）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 368, y: 40, w: 316, h: 130, label: 'in-batch dedup（双阈值 32 / 32）' }));
  body.push(card2(UID, 384, 76, 130, 40, 'leader 请求', '先算 800 token 前缀', { g: 'warm', ts: 9, ss: 6.8 }));
  body.push(card2(UID, 538, 76, 130, 40, '跟进请求', '命中 > 32 → 压到队尾', { g: 'cool', ts: 9, ss: 6.8 }));
  body.push(edge([514, 96], [538, 96], { pulse: true, dur: 1, delay: 0.5, uid: UID, eid: 'd1' }));
  body.push(arrowHead(538, 96, 1, 0));
  body.push(cap(384, 136, '共享 800 token 未缓存前缀：不 dedup 各算一遍', { size: 8.5 }));
  body.push(cap(384, 156, 'dedup 后第二条直接命中 → 省 12 TFLOP（线性项）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 186, w: 648, h: 110, label: 'new_token_ratio：预留多少未来 decode 的 KV' }));
  body.push(cap(52, 226, 'init 0.7', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="214" width="400" height="14" rx="3"/>`);
  body.push(cap(558, 226, '≈ 358 token ≈ 44.8 MiB/请求', { size: 8.5 }));
  body.push(cap(52, 254, '衰减 0.098', { mono: true, size: 9 }));
  body.push(propBar(150, 242, 400, 14, 6.3 / 44.8, 'seal', 0.4));
  body.push(cap(214, 254, '≈ 50 token ≈ 6.3 MiB —— 同一请求预留差 7×', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 278, '条长按 MiB 真比例（44.8 : 6.3 ≈ 7 : 1）；max_new_tokens = 512', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 310, 648, '悲观起步防准入过满触发 retract，随观测放松；retract 后按实测重估 (已解码 + 20 × 请求数) / (max_new_tokens 总和 + 1)', { h: 26, size: 9.5 }));

  return scene(720, 350, body, { label: '准入三件事：队首六十四个窗口内做前缀匹配给开销封顶，批内共享前缀去重让跟进者直接命中，预留比例从零点七衰减到零点零九八' }).svg();
}

/* ============================================================
 * 6.2 §7（afterHeading）— 负载缩放：边界收窄 × 预算放大 + 延迟器
 * ============================================================ */
function loadScaled() {
  const UID = 'i6r';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '负载越重，短作业优先的范围越窄、prefill 预算越大', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 400, h: 180, label: 'boundary / budget 随 backlog 缩放（C=2048, K=4）' }));
  body.push(cap(130, 76, 'boundary', { size: 8, mono: true, color: 'var(--ink-faint)' }));
  body.push(cap(300, 76, 'budget', { size: 8, mono: true, color: 'var(--ink-faint)' }));
  [[8192, 2048, 512, '512'], [16384, 2048, 1024, '1024'], [24576, 1024, 2048, '2048 达帽'], [32768, 512, 2048, '无 cap']].forEach(([B, bd, bg, lab], i) => {
    const y = 84 + i * 30;
    body.push(cap(52, y + 11, `B=${B}`, { mono: true, size: 8.5 }));
    body.push(propBar(130, y, 120, 12, bd / 2048, 'soft', 0.2 + i * 0.2));
    body.push(cap(256, y + 11, String(bd), { mono: true, size: 8 }));
    body.push(propBar(300, y, 84, 12, bg / 2048, 'warm', 0.3 + i * 0.2));
    body.push(cap(390, y + 11, lab, { mono: true, size: 8 }));
  });
  body.push(cap(52, 212, '两列各按 token 真比例（满格都是 2048）；B 是 backlog，不是批内请求数', { size: 8, color: 'var(--ink-faint)' }));

  body.push(zone({ x: 452, y: 40, w: 232, h: 180, label: 'PrefillDelayer：该不该等' }));
  body.push(cap(468, 78, 'slot 条件：剩余 decode slot', { size: 8.5 }));
  body.push(cap(468, 94, '装不下最近 prefill 批高水位', { size: 8.5 }));
  body.push(cap(468, 116, 'queue 条件（opt-in）：waiting', { size: 8.5 }));
  body.push(cap(468, 132, '攒不够大 prefill 批就延迟', { size: 8.5 }));
  body.push(callout(468, 146, 200, '低水位是安全阀：池快空 → 强制放行', { h: 24, size: 8.5 }));
  body.push(cap(468, 192, '用 TTFT 换批效率，不是 KV 容量压力', { size: 8.5 }));

  body.push(callout(36, 236, 648, '轻载保延迟（预算小、短作业优先范围宽），重载保吞吐（预算放大到 C、序趋近 FCFS 防饥饿）', { h: 26, size: 9.5 }));
  body.push(tile(UID, 36, 276, 208, 'decay 起点 D_start', '16384 token'));
  body.push(tile(UID, 256, 276, 208, 'halving H = K·C', '8192 token'));
  body.push(tile(UID, 476, 276, 208, '预算达帽 B_full', '24576 token', { g: 'warm' }));
  body.push(cap(36, 346, 'dynamic_chunk_sizer 求 chunk size 本身，与这里的准入预算正交（4.3 §6）；配置经 runtime_context get_schedule() 读取', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 364, body, { label: '负载缩放：backlog 从八千涨到三万二，短作业优先边界从两千缩到五百，prefill 预算从五百放到无上限；延迟器按批效率而非 KV 容量决定等不等' }).svg();
}

/* ============================================================
 * 6.2 §9（afterHeading）— 名字都叫 overlap，层次不同：调度层 vs 算子层
 * ============================================================ */
function twoLevelOverlap() {
  const UID = 'i6s';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '名字里都有 overlap，层次完全不同：调度层 CPU↔GPU vs 算子层 compute↔comm', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 316, h: 150, label: '调度层（本章主线）' }));
  body.push(card2(UID, 52, 76, 284, 40, 'CPU 调度 ↔ GPU 执行', 'event_loop_overlap + FutureMap', { g: 'warm', ts: 10 }));
  body.push(card2(UID, 52, 126, 284, 40, '迭代级：一次一个 batch', '结果处理延迟一拍，GPU 零空闲', { g: 'mid', ts: 10 }));
  body.push(edge([194, 116], [194, 126], { pulse: true, dur: 1, delay: 0.4, uid: UID, eid: 'o1' }));
  body.push(arrowHead(194, 126, 0, 1));

  body.push(zone({ x: 368, y: 40, w: 316, h: 150, label: '算子层（batch_overlap/）' }));
  body.push(card2(UID, 384, 76, 284, 40, 'TBO：batch 切两半 ping-pong', '一半的 dispatch / combine ↔ 另一半计算', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 384, 126, 284, 40, 'SBO：单批内双流', 'combine ↔ down-gemm（SboFlags L28）', { g: 'cool', ts: 9.5, ss: 7 }));

  body.push(callout(36, 204, 648, '目录名易误导：batch_overlap/ 不是 overlap scheduler；两套代码、两个层次，可以叠加', { h: 26, size: 10 }));

  body.push(card2(UID, 52, 244, 148, 52, 'overlap scheduler', 'CPU↔GPU · 迭代级', { g: 'warm', ts: 8.6, ss: 7 }));
  body.push(card2(UID, 212, 244, 148, 52, 'TBO / SBO', 'compute↔comm · 批内', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 372, 244, 148, 52, 'vLLM DBO', '批切两半 + 两线程', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 532, 244, 148, 52, 'NanoFlow', '设备内 nano-batch', { g: 'mid', ts: 9.5, ss: 7 }));

  body.push(cap(36, 320, '通信与 EP 部署在 8.1；vLLM DBO 在 5.3；NanoFlow 的设备内流水在 3.4 §7（F_max ≤ 3）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 338, body, { label: '两种重叠的层次区分：调度层重叠 CPU 与 GPU 按迭代推进，算子层把一个批切两半或开双流让通信与计算重叠，四机制并列对照' }).svg();
}

/* ============================================================
 * 6.3 §2（afterHeading）— 亚 MB 小消息：拼延迟不拼带宽
 * ============================================================ */
function smallMessage() {
  const UID = 'i6t';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'decode 的 all-reduce 不到 1 MiB：拼的是延迟，不是带宽', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(card2(UID, 36, 56, 140, 52, '64', 'decode batch', { g: 'mid', ts: 15, ss: 7.5 }));
  body.push(card2(UID, 196, 56, 140, 52, '7168', 'd_model（V3）', { g: 'mid', ts: 15, ss: 7.5 }));
  body.push(card2(UID, 356, 56, 140, 52, '2 B', 'bf16 每元素', { g: 'mid', ts: 15, ss: 7.5 }));
  body.push(gradCard(UID, 'seal', 516, 56, 168, 52, STROKE.seal));
  body.push(cap(600, 82, '0.875 MiB', { mono: true, size: 15, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(600, 98, '917504 B', { mono: true, size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  [[176, 196], [336, 356], [496, 516]].forEach(([a, b], i) => {
    body.push(edge([a, 82], [b, 82], { pulse: true, dur: 1, delay: i * 0.3, uid: UID, eid: `m${i}` }));
    body.push(arrowHead(b, 82, 1, 0));
    body.push(cap((a + b) / 2, 74, i === 2 ? '=' : '×', { size: 10, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 124, 648, '亚 MB 级小消息：延迟项主导，带宽项几乎不起作用（decode TP 延迟全表在 8.1）', { h: 26, size: 10 }));

  body.push(zone({ x: 36, y: 164, w: 648, h: 100, label: '按消息大小与拓扑选路（device_communicators/）' }));
  body.push(card3(UID, 52, 192, 300, 56, '小消息：域内 custom kernel', 'CustomAllreduce / V2 · TorchSymmMem', '省 launch 与协议开销', { g: 'warm', mono: false, ts: 10, ss: 7.2 }));
  body.push(card3(UID, 368, 192, 300, 56, '大消息：ring 类算法', 'pynccl / pymscclpp（NCCL / MSCCL++）', '摊带宽', { g: 'cool', mono: false, ts: 10, ss: 7.2 }));

  body.push(tile(UID, 36, 278, 316, 'serving 每层 all-reduce', '2 次（无 backward）', { g: 'warm' }));
  body.push(tile(UID, 368, 278, 316, 'training 每层', '4 次（含反向）'));

  return scene(720, 344, body, { label: '一次 all-reduce 的消息量等于批六十四乘隐藏宽七千一百六十八乘两字节，约零点八七五 MiB；小消息走域内定制核，大消息走 ring 类算法' }).svg();
}

/* ============================================================
 * 6.3 §3（afterHeading）— EPLB 三件分离 + 弹性 EP 状态机
 * ============================================================ */
function eplbLoop() {
  const UID = 'i6u';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'expert 负载漂移谁来管：测量、决策、执行三件分离', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(card3(UID, 36, 56, 200, 76, '测量', 'ExpertDistributionRecorder L135', '五种 gatherer 按 DeepEP 模式分', { g: 'cool', mono: false, ts: 11, ss: 7 }));
  body.push(card3(UID, 256, 56, 200, 76, '决策', 'EPLBManager L29', '重分配窗 ≥ 统计窗（构造断言）', { g: 'warm', mono: false, ts: 11, ss: 7 }));
  body.push(card3(UID, 476, 56, 208, 76, '执行', 'rebalance_experts L171', '新布局落 dispatch 表 + 搬权重', { g: 'mid', mono: false, ts: 11, ss: 7 }));
  [[236, 256], [456, 476]].forEach(([a, b], i) => {
    body.push(edge([a, 94], [b, 94], { pulse: true, dur: 1.1, delay: 0.3 + i * 0.4, uid: UID, eid: `e${i}` }));
    body.push(arrowHead(b, 94, 1, 0));
  });

  body.push(callout(36, 148, 648, '窗口断言的理由：重分配窗口小于统计窗口，环形缓冲会混入陈旧数据（源码注释逐字）', { h: 26, size: 10 }));

  body.push(zone({ x: 36, y: 188, w: 648, h: 96, label: '弹性 EP：扩缩域做成状态机（elastic_ep/）' }));
  [['ScaleCohort L30', 52, 118], ['register L37', 178, 96], ['validate L65', 282, 100], ['ElasticEPState L99', 390, 130], ['StateManager L132', 528, 140]].forEach(([t, x, w]) => {
    body.push(gradCard(UID, 'cool', x, 216, w, 26, STROKE.cool, 6));
    body.push(cap(x + w / 2, 233, t, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 266, '扩缩后 update_dp_attention_for_elastic_ep L77 更新 attention DP 宽度；新 rank 从备份取 expert，不重读 checkpoint', { size: 8.5 }));

  body.push(cap(36, 306, '算法与生产配置（冗余数 / 统计窗 / 重分配周期 / moe_lb 实测）在 7.4；训练侧负载不均衡见 training 5.4', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 324, body, { label: 'expert 负载均衡三件分离：统计器按 dispatch 模式计数，管理器断言重分配窗覆盖统计窗，算法把新布局落到 dispatch 表并搬权重；弹性扩缩做成状态机' }).svg();
}

/* ============================================================
 * 6.3 §5（afterHeading）— 发送字节：KV 本体主导，aux 百万分之六
 * ============================================================ */
function sendBytes() {
  const UID = 'i6v';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '发送字节几乎全是 KV 本体：aux 只占百万分之六', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(52, 77, 'KV 本体', { size: 9 }));
  body.push(cap(130, 58, '全发情形（T_hit=0）', { size: 8, color: 'var(--ink-faint)' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="130" y="64" width="515" height="16" rx="3"/>`);
  body.push(cap(652, 77, '2.14 GiB', { mono: true, size: 8.5 }));
  body.push(cap(52, 103, 'aux', { size: 9 }));
  body.push(`<g class="sig-bar" style="--i:0.5"><rect class="dia-bar dia-bar-seal" x="130" y="92" width="2" height="16" rx="1"/></g>`);
  body.push(cap(140, 103, '14.4 KB ≈ 6×10⁻⁶ —— 真比例不足 1 px，这里画 2 px 才看得见', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(130, 126, '尺度注：KV 条 = 全发 2.14 GiB = 515 px；下方发送范围与时间 = 命中 8192 后 1.61 GiB，两情形不同；aux 真比例 0.003 px，画 2 px 才可见', { size: 8, color: 'var(--ink-faint)' }));

  body.push(tile(UID, 36, 142, 208, '发送范围（T=32768，命中 8192）', '24576 × 70272 B ≈ 1.61 GiB', { vsize: 10 }));
  body.push(tile(UID, 256, 142, 208, '整条 400 Gbps = 50 GB/s', 't_send ≈ 34.5 ms', { g: 'warm', vsize: 12 }));
  body.push(tile(UID, 476, 142, 208, '每卡份额 6.25 GB/s', 't_send ≈ 276 ms', { g: 'warm', vsize: 12, seal: true }));

  body.push(cap(52, 227, '50 GB/s', { mono: true, size: 8.5 }));
  body.push(propBar(130, 216, 400, 14, 34.5 / 276, 'warm', 0.3));
  body.push(cap(186, 227, '34.5 ms', { size: 8.5 }));
  body.push(cap(52, 253, '6.25 GB/s', { mono: true, size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="130" y="242" width="400" height="14" rx="3"/>`);
  body.push(cap(538, 253, '276 ms（8 GPU 共享 400 Gbps）', { size: 8.5 }));
  body.push(cap(130, 274, '条长按时间真比例（276 : 34.5 = 8 : 1）；两时间均按命中后 1.61 GiB 计，非上方全发 2.14 GiB', { size: 8, color: 'var(--ink-faint)' }));

  body.push(callout(36, 290, 648, '页粒度决定描述符数：b=64 → 512 页 × 61 层 = 31232 个；mooncake 把连续页聚成大块，一段一个描述符', { h: 26, size: 9.5 }));
  body.push(cap(36, 336, 'checksum 覆盖发送范围；P/D 的 TP 宽度不一致时跳过校验（digest 范围与本地切片不可比），不是误报', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 354, body, { label: '发送字节构成：全发情形 KV 本体二点一四 GiB 占绝对主导，首 token 元数据十四点四 KB 只占百万分之六；命中八千一百九十二后发送一点六一 GiB，传输时间按带宽真比例对照，页描述符靠聚合连续页减少' }).svg();
}

/* ============================================================
 * 6.3 §7（afterHeading）— 都叫 KV，装的不是一回事：权重存储 vs KV 传输
 * ============================================================ */
function nameCollision() {
  const UID = 'i6w';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '都叫 KV，装的完全不是一回事：权重存储 vs attention KV 传输', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 316, h: 140, label: 'connector/（权重 / 文件存储）', tone: 'seal' }));
  body.push(card2(UID, 52, 76, 284, 40, 'BaseKVConnector L75', 'redis 型 key-value 存储，装权重 / 文件字节', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(cap(52, 140, '抽象方法只有两个：weight_iterator(rank) / pull_files()', { size: 8.5 }));
  body.push(cap(52, 158, '实现族：S3 / Redis / AzureBlob / RemoteInstance', { size: 8.5 }));

  body.push(zone({ x: 368, y: 40, w: 316, h: 140, label: 'disaggregation/base/conn.py（PD 数据面）' }));
  body.push(card2(UID, 384, 76, 284, 40, 'BaseKVSender / BaseKVReceiver', 'attention KV 的 RDMA 直写（§5 四抽象）', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(cap(384, 140, 'KVPoll 五态 + KVArgs 注册 + send_metadata', { size: 8.5 }));
  body.push(cap(384, 158, '两族接口无继承关系，按类名搜会踩坑', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(callout(36, 194, 648, '类名相同、语义两族：PD 的 KV 传输接口只在 disaggregation/base/conn.py', { h: 26, size: 10 }));

  body.push(zone({ x: 36, y: 234, w: 648, h: 84, label: 'checkpoint_engine/：权重更新通道（不是 KV）' }));
  body.push(cap(52, 270, 'update_weights_from_ipc（engine.py L1790）+ release / resume_memory_occupation（L1899 / L1905）成对', { size: 9 }));
  body.push(cap(52, 292, '权重更新后必须 flush KV cache：权重是 cache 版本元组的分量，旧权重算的 KV 对新权重无效', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 332, body, { label: '两个同名族的区分：connector 目录的 KV 是权重文件存储，disaggregation 目录的 KV 是 attention 缓存传输；权重更新走 checkpoint engine 的 IPC 通道并须清空缓存' }).svg();
}

/* ============================================================
 * 6.2 §8（afterHeading）— DP controller：四种负载均衡 × 三层 LB
 * ============================================================ */
function dpController() {
  const UID = 'i6x';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'DP attention controller：请求派给负载最轻的 worker，每个 worker 自带调度器与基数树', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(card2(UID, 36, 44, 180, 48, 'DataParallelController', 'L159 · 请求级分发', { g: 'warm', ts: 9.5, ss: 7 }));
  [[292, 'DP rank 0'], [428, 'DP rank 1'], [564, 'DP rank 2']].forEach(([x, t]) => {
    body.push(card2(UID, x, 44, 120, 48, t, '独立调度器 + 基数树', { g: 'cool', ts: 9.5, ss: 7 }));
  });
  const bus = 'M 126 92 V 108 H 624 V 92';
  body.push(`<path class="dia-edge strong" d="${bus}"/>`);
  body.push(easePulse(bus, 0.3, 2.2));
  [352, 488].forEach((x) => {
    body.push(`<line class="dia-edge strong" x1="${x}" y1="108" x2="${x}" y2="92"/>`);
    body.push(arrowHead(x, 92, 0, -1));
  });
  body.push(arrowHead(624, 92, 0, -1));
  body.push(cap(376, 122, 'dispatch：选负载最小的 rank（argmin）', { size: 8.5, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 136, w: 648, h: 160, label: '四种负载均衡方法（LoadBalanceMethod L106）' }));
  [
    ['ROUND_ROBIN', '轮转 · 无状态基线', 'panel'],
    ['FOLLOW_BOOTSTRAP_ROOM', '跟随 PD bootstrap room（prefill 侧定）', 'cool'],
    ['TOTAL_REQUESTS', '选 running + waiting 请求数最小', 'mid'],
    ['TOTAL_TOKENS', '选 total_tokens 最小（同值比请求数）', 'warm'],
  ].forEach(([name, metric, g], i) => {
    body.push(row2(UID, 52, 168 + i * 32, 616, 28, name, metric, { g, nsize: 9.5, msize: 9 }));
  });

  body.push(zone({ x: 36, y: 308, w: 648, h: 84, label: 'DPBudget L123：负载快照怎么用' }));
  body.push(card2(UID, 52, 342, 140, 36, 'shm 快照', 'update_budget', { g: 'cool', ts: 9, ss: 7 }));
  body.push(card2(UID, 212, 342, 150, 36, 'timestamp 跳过 stale', '只信新鲜快照', { g: 'cool', ts: 9, ss: 7 }));
  body.push(card2(UID, 382, 342, 130, 36, '挑最轻 argmin', '(tokens, requests) 字典序', { g: 'warm', ts: 9, ss: 7 }));
  body.push(card2(UID, 532, 342, 136, 36, '分发后 +1', '启发式补负载', { g: 'warm', ts: 9, ss: 7 }));
  [[192, 212, 0.2], [362, 382, 0.5], [512, 532, 0.8]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 360], [b, 360], { pulse: true, dur: 1, delay: dl, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(b, 360, 1, 0));
  });

  body.push(callout(36, 404, 648, '+1 启发式：同一快照内连续 dispatch 不会全压一个 rank；这是请求级 LB，worker 内部的 cache-aware 排序（§6）是第二层', { h: 26, size: 9.5 }));

  body.push(card2(UID, 52, 446, 196, 44, '① 请求级 · controller', '分发选 rank（本节）', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 262, 446, 196, 44, '② 排序级 · worker', 'cache-aware 准入（§6）', { g: 'mid', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 472, 446, 196, 44, '③ 实例级 · router', '近似树路由（8.4 / 9.2）', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(cap(36, 510, 'blog 实测：DP attention 1.9× decode 吞吐（8×H100，DeepSeek-Coder-V2-Instruct-FP8）；router 层至多 1.9× 吞吐 / 3.8× 命中率', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 524, body, { label: 'DP 控制器把请求分发给多个自带调度器与基数树的 worker，四种负载均衡方法按请求数或 token 数挑最轻的 rank，负载快照来自共享内存并跳过陈旧读数，分发后给目标 rank 补一；请求级、排序级、实例级三层负载均衡' }).svg();
}

/* ============================================================
 * 6.2 §10（afterHeading）— 同源对照：SGLang / NanoFlow → DeepInfer × 确定性耦合
 * ============================================================ */
function lineageCompare() {
  const UID = 'i6y';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '同一个目标：把 CPU 调度藏进 GPU 执行 —— 四个系统，依赖解析各不相同', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 40, w: 648, h: 84, label: '调度侧耦合：确定性也要管准入' }));
  body.push(card2(UID, 52, 74, 180, 36, 'deterministic 模式', 'batch-invariant kernels', { g: 'cool', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 252, 74, 190, 36, 'exact_chunk_fill 关闭', 'schedule_policy L1125-1131', { g: 'warm', ts: 9.5, ss: 7 }));
  body.push(card2(UID, 462, 74, 206, 36, 'chunk 末端对齐 page', '放弃精确填满 chunk 的自由度', { g: 'mid', ts: 9.5, ss: 7 }));
  [[232, 252, 0.2], [442, 462, 0.6]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 92], [b, 92], { pulse: true, dur: 1, delay: dl, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(b, 92, 1, 0));
  });

  body.push(zone({ x: 36, y: 136, w: 648, h: 184, label: '四系统对照：重叠目标 × 依赖解析' }));
  [
    ['SGLang', 'CPU 调度 ↔ GPU 执行（迭代级）', 'FutureMap 中继 · GPU 流序', '本章 §2-§5', 'warm'],
    ['vLLM V1', '同', 'placeholder · worker 侧解析', '5.2', 'cool'],
    ['DeepInfer', '同', '仿 SGLang / NanoFlow（官方自认）', '7.1', 'mid'],
    ['NanoFlow', 'compute / memory / network（设备内）', 'nano-batch 流水', '3.4 §7', 'cool'],
  ].forEach(([name, target, resolve, anchor, g], i) => {
    const y = 168 + i * 38;
    body.push(gradCard(UID, g, 52, y, 120, 32, STROKE[g], 8));
    body.push(cap(112, y + 20, name, { mono: true, size: 9.5, anchor: 'middle' }));
    body.push(cap(186, y + 20, target, { size: 9 }));
    body.push(cap(430, y + 20, resolve, { size: 9 }));
    body.push(cap(668, y + 20, anchor, { size: 8, anchor: 'end', mono: true, color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 332, 648, 'DeepInfer 官方 doc 自认 lineage：Following existing implementations (SGLang, NanoFlow)；v0.4 blog 也自认想法来自 NanoFlow', { h: 26, size: 9.5 }));
  body.push(cap(36, 378, 'vLLM 的 placeholder 在 CPU 侧占位、worker 侧解析；SGLang 当前实现是 pool-indexed relay、GPU 流上 gather（§3）—— 目标相同，解析不同', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 396, 'NanoFlow 是算子层版本（F_max ≤ 3），本章是调度层版本 —— 两者叠加不冲突；确定性 kernel 机制见 3.4 §6', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: '确定性模式关闭精确填满 chunk 让末端对齐页；四系统对照：SGLang 用 GPU 流中继、vLLM 用占位符、DeepInfer 官方自认仿 SGLang 与 NanoFlow、NanoFlow 是设备内算子层流水' }).svg();
}

/* ============================================================
 * 6.3 §6（afterHeading）— mooncake / nixl：同一接口，两个传输引擎
 * ============================================================ */
function backendTwins() {
  const UID = 'i6z';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'mooncake 与 nixl：上层接口一字不差，差异只在底下的传输引擎', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(52, 58, 'TransferBackend（utils.py L1006）：', { size: 9 }));
  [['mooncake', 250, 'warm'], ['mori', 338, 'cool'], ['nixl', 426, 'warm'], ['ascend', 514, 'cool'], ['fake', 602, 'cool']].forEach(([t, x, g]) => {
    body.push(gradCard(UID, g, x, 44, 80, 24, STROKE[g], 6));
    body.push(cap(x + 40, 60, t, { mono: true, size: 8, anchor: 'middle' }));
  });

  body.push(zone({ x: 36, y: 80, w: 648, h: 64, label: '上层接口完全一致' }));
  body.push(cap(52, 124, 'KVArgs 注册 · KVPoll 五态 · send_metadata 地址协商 —— 两个 backend 实现同一组四抽象', { size: 9.5 }));
  [194, 526].forEach((x, i) => {
    body.push(`<path class="dia-edge" d="M ${x} 144 V 156"/>`);
    body.push(easePulse(`M ${x} 144 V 156`, 0.2 + i * 0.4, 1.2));
    body.push(arrowHead(x, 156, 0, 1));
  });

  body.push(gradCard(UID, 'panel', 36, 156, 316, 150, STROKE.panel));
  body.push(cap(52, 178, 'mooncake · Mooncake 生态', { size: 11, weight: '650' }));
  ['MooncakeKVManager L364（conn.py 4060 行）', '底座：MooncakeTransferEngine L117（§2）', '发送族：kvcache 直传 / staged 中转 / dcp / slice', 'aux 元数据（另有 TCP 变体 send_aux_tcp）', 'Segment · BatchTransfer · 多 NIC 池化（2.4 §5）', '连续页聚成大块，一段一个描述符（§5）'].forEach((t, i) => {
    body.push(cap(52, 198 + i * 16, t, { size: 8.5, color: i === 0 ? 'var(--ink-soft)' : 'var(--ink-faint)' }));
  });

  body.push(gradCard(UID, 'panel', 368, 156, 316, 150, STROKE.panel));
  body.push(cap(384, 178, 'nixl · Dynamo 生态', { size: 11, weight: '650' }));
  ['NixlKVManager L531（conn.py 3856 行）', '底座：UCX / GDR / RDMA 传输抽象层', '发送族：kvcache / dcp / mixed / staged / aux', 'agent API / descriptor 语义详展 8.3', 'register_buffer_to_engine L2153 注册 KVArgs', '四抽象同构：Sender L3843 / Receiver L3851'].forEach((t, i) => {
    body.push(cap(384, 198 + i * 16, t, { size: 8.5, color: i === 0 ? 'var(--ink-soft)' : 'var(--ink-faint)' }));
  });

  body.push(callout(36, 318, 648, 'MLA 模型开 SGLANG_DISAGG_STAGING_BUFFER → 直接 raise（prefill.py L322-325）：单 latent 布局与 staging 网格不匹配，MLA 走直传路径', { h: 26, size: 9.5 }));
  body.push(cap(36, 364, '选型跟着部署栈走（Mooncake 生态 / Dynamo 生态），不跟着接口走；fake backend 供测试（FAKE_BOOTSTRAP_HOST = 2.2.2.2）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 382, 'mori / ascend 与 encoder / transport 子目录已扩展（2026-11-23 核实），超出本章范围', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 396, body, { label: '传输后端五值枚举，mooncake 与 nixl 实现同一组注册、状态机与地址协商接口，差异只在传输引擎与发送族；MLA 模型开 staging 缓冲会直接报错，须走直传路径' }).svg();
}

/* ============================================================
 * 6.3 §8（afterHeading）— piecewise 引擎侧：切分 × 编译 × 按 size 捕图
 * ============================================================ */
function piecewiseEngine() {
  const UID = 'i6aa';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, 'piecewise 的引擎侧实现：在 attention 算子处切分，编译子图，按批大小捕图', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(tile(UID, 36, 44, 208, 'capture_sizes', '批大小列表 · shape 特化', { vsize: 9.5 }));
  body.push(tile(UID, 256, 44, 208, 'compiler', 'eager / inductor 二值', { vsize: 10 }));
  body.push(tile(UID, 476, 44, 208, 'split_ops', 'SPLIT_OPS attention 算子表', { vsize: 9 }));

  body.push(zone({ x: 36, y: 104, w: 648, h: 110, label: '实现件链条（backend.py / cuda_piecewise_backend.py）' }));
  body.push(card3(UID, 52, 138, 148, 56, 'torch.fx 图', 'PiecewiseCompileInterpreter', 'L279 · 按 SplitItem L223 切段', { g: 'cool', mono: false, ts: 9, ss: 6.8 }));
  body.push(card3(UID, 216, 138, 148, 56, 'attention 算子处切分', 'split_ops = SPLIT_OPS', '3.4 切分点的 SGLang 对应物', { g: 'warm', mono: false, ts: 9, ss: 6.8 }));
  body.push(card3(UID, 380, 138, 148, 56, '编译子图', 'SGLangBackend L371', 'CompilerManager L82', { g: 'mid', mono: false, ts: 9, ss: 6.8 }));
  body.push(card3(UID, 544, 138, 140, 56, '按 size 捕子图', 'CUDAPiecewiseBackend L49', 'ConcreteSizeEntry L33', { g: 'mid', mono: false, ts: 9, ss: 6.8 }));
  [[200, 216, 0.2], [364, 380, 0.6], [528, 544, 1.0]].forEach(([a, b, dl], i) => {
    body.push(edge([a, 166], [b, 166], { pulse: true, dur: 1, delay: dl, uid: UID, eid: `p${i}` }));
    body.push(arrowHead(b, 166, 1, 0));
  });

  body.push(cap(36, 230, 'inductor 路线开 horizontal fusion（configure_inductor）：注释例就是把 q_norm + k_norm 融成一个 triton kernel', { size: 9.5 }));
  body.push(cap(129, 244, '+', { size: 9, anchor: 'middle' }));
  body.push(gradCard(UID, 'cool', 36, 246, 90, 24, STROKE.cool, 6));
  body.push(cap(81, 262, 'q_norm', { mono: true, size: 8, anchor: 'middle' }));
  body.push(gradCard(UID, 'cool', 134, 246, 90, 24, STROKE.cool, 6));
  body.push(cap(179, 262, 'k_norm', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge([224, 258], [252, 258], { pulse: true, dur: 1, delay: 1.4, uid: UID, eid: 'f' }));
  body.push(arrowHead(252, 258, 1, 0));
  body.push(gradCard(UID, 'warm', 252, 246, 180, 24, STROKE.warm, 6));
  body.push(cap(342, 262, '单个 triton kernel', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(448, 262, 'combo_kernels = True · configure_inductor', { size: 8, mono: true, color: 'var(--ink-faint)' }));

  body.push(row2(UID, 36, 284, 316, 44, 'SGLang：piecewise 单路线', '表达力换简单性', { g: 'warm', nsize: 9.5, msize: 9 }));
  body.push(row2(UID, 368, 284, 316, 44, 'vLLM：双枚举矩阵', 'CompilationMode 四级 × CUDAGraphMode 五模式', { g: 'cool', nsize: 9.5, msize: 7.5 }));

  body.push(callout(36, 340, 648, '机制与 replay 正确性命题（指针固定 + 内容可见 + 顺序保持）见 3.4；decode 实例的 capture_sizes 只需覆盖 decode 批大小', { h: 26, size: 9.5 }));
  body.push(cap(36, 386, 'compile_phase / pass_manager / inductor_pass 管编译阶段与融合 pass；npu / xpu 各有 piecewise 变体（只提一句）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 400, body, { label: '分段编译引擎侧：配置面给出捕获批大小列表、编译器二值与切分算子表，解释器按切分项把图分段，编译子图后按具体批大小捕获；水平融合把两个归一化小核并成一个核' }).svg();
}

/* ============================================================
 * 6.3 §10（afterHeading）— 三条 PD 接口形态：内置协议 / connector / 存储为中心
 * ============================================================ */
function pdThreeRoutes() {
  const UID = 'i6ab';
  const body = [];
  body.push(gradDefs(UID, RAMP));

  body.push(cap(36, 24, '三个引擎的 PD 接口形态：引擎内置协议 / connector 抽象 / 存储为中心', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 44, 208, 150, STROKE.warm));
  body.push(cap(52, 66, 'SGLang', { size: 12, weight: '650' }));
  body.push(cap(52, 84, '引擎内置双向协议', { size: 9.5, color: 'var(--seal-deep)' }));
  ['sender / receiver 在同一调度', '事件循环里 poll', 'bootstrap 撮合 + KV 传输', '都是引擎自己的组件', 'PD 一等部署模式，不是插件'].forEach((t, i) => {
    body.push(cap(52, 106 + i * 16, t, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(gradCard(UID, 'cool', 256, 44, 208, 150, STROKE.cool));
  body.push(cap(272, 66, 'vLLM', { size: 12, weight: '650' }));
  body.push(cap(272, 84, 'connector 抽象', { size: 9.5, color: 'var(--ink-soft)' }));
  ['KVConnectorBase_V1 按角色', 'scheduler / worker 分件', 'nixl push/pull 双模', 'MultiConnector 组合多后端', '通用性换接口层数'].forEach((t, i) => {
    body.push(cap(272, 106 + i * 16, t, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  body.push(gradCard(UID, 'mid', 476, 44, 208, 150, STROKE.mid));
  body.push(cap(492, 66, 'DeepInfer', { size: 12, weight: '650' }));
  body.push(cap(492, 84, '存储为中心', { size: 9.5, color: 'var(--ink-soft)' }));
  ['KV 经专用 3FS 集群中转', '非点对点 RDMA 直传', '任何 prefill 机命中任何前缀', '存储与计算 autoscaling 解耦', '代价：多一跳 + 独立存储硬件'].forEach((t, i) => {
    body.push(cap(492, 106 + i * 16, t, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  const chip = (x, t, g) => {
    body.push(gradCard(UID, g, x, 214, 48, 24, STROKE[g], 6));
    body.push(cap(x + 24, 230, t, { mono: true, size: 7, anchor: 'middle' }));
  };
  chip(52, 'prefill', 'warm'); chip(180, 'decode', 'warm');
  body.push(edge([100, 226], [180, 226], { pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 's1' }));
  body.push(arrowHead(180, 226, 1, 0));
  body.push(cap(140, 252, '点对点直传 · 一跳', { size: 8, anchor: 'middle' }));

  chip(272, 'prefill', 'cool');
  body.push(gradCard(UID, 'cool', 336, 214, 64, 24, STROKE.cool, 6));
  body.push(cap(368, 230, 'connector', { mono: true, size: 7, anchor: 'middle' }));
  chip(416, 'decode', 'cool');
  body.push(edge([320, 226], [336, 226], { pulse: true, dur: 1, delay: 0.6, uid: UID, eid: 'v1' }));
  body.push(arrowHead(336, 226, 1, 0));
  body.push(edge([400, 226], [416, 226], { pulse: true, dur: 1, delay: 0.9, uid: UID, eid: 'v2' }));
  body.push(arrowHead(416, 226, 1, 0));
  body.push(cap(368, 252, 'connector 层中转', { size: 8, anchor: 'middle' }));

  chip(492, 'prefill', 'mid');
  body.push(gradCard(UID, 'mid', 556, 214, 64, 24, STROKE.mid, 6));
  body.push(cap(588, 230, '3FS 集群', { size: 7, anchor: 'middle' }));
  chip(636, 'decode', 'mid');
  body.push(edge([540, 226], [556, 226], { pulse: true, dur: 1, delay: 1.2, uid: UID, eid: 'd1' }));
  body.push(arrowHead(556, 226, 1, 0));
  body.push(edge([620, 226], [636, 226], { pulse: true, dur: 1, delay: 1.5, uid: UID, eid: 'd2' }));
  body.push(arrowHead(636, 226, 1, 0));
  body.push(cap(588, 252, '存储中转 · 多一跳网络', { size: 8, anchor: 'middle' }));

  body.push(callout(36, 268, 648, '选型：集群内 P/D 低延迟交接 → 点对点直传；跨集群前缀共享 / 故障域隔离 → 存储中转', { h: 26, size: 10 }));
  body.push(cap(36, 314, '其余轴的基线（8.4 只引用本表）：并行配置面 / 组结构 / 小消息通信 / EPLB / 弹性 EP / 权重更新 / 编译 —— 见 §10 对照表', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 332, 'PD 原理（goodput / xPyD 配比 / 传输 vs 重算临界）在 8.2；传输带宽在 8.3；系统级对照与选型在 8.4', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 346, body, { label: '三条 PD 接口形态：SGLang 引擎内置双向协议点对点直传，vLLM 连接器抽象按角色分件，DeepInfer 存储为中心经 3FS 集群中转多一跳；集群内低延迟交接选直传，跨集群共享选存储中转' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    replacesBlock: 0,
    title: '前端 DSL × 协同设计的运行时：完整 prompt 契约',
    svg: frontendRuntime,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    replacesBlock: 1,
    title: '三进程链数据流：ZMQ + msgspec × 同进程执行体',
    svg: threeProcessChain,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    replacesBlock: 2,
    title: '两级池：req_to_token 索引 → token_to_kv 字节',
    svg: twoLevelPool,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    afterHeading: /^## 4\. /,
    title: '压缩基数树：命中共享 / 分歧分裂 / 最旧叶先驱逐 × 锁保护',
    svg: radixTree,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    afterHeading: /^## 2\. /,
    title: '前端原语：描述对象 × 异步流 × fork 复制文本',
    svg: frontendPrimitives,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    afterHeading: /^## 6\. /,
    title: 'compressed FSM：确定串一次 forward 写完',
    svg: compressedFsm,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    afterHeading: /^## 7\. /,
    title: '调用级投机：input 费 3060 → 1002 token',
    svg: apiSpeculation,
  },
  {
    dim: 'inference',
    slug: '06-sglang/01-sglang-architecture',
    afterHeading: /^## 8\. /,
    title: '三条轴对照 vLLM：进程边界 / 命中粒度 / 通道',
    svg: engineAxes,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    replacesBlock: 0,
    title: 'overlap 时序：后处理与调度填进 GPU 前向（同一时间比例）',
    svg: overlapTimeline,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 1\. /,
    title: '一个 decode 步拆开：CPU 1 ms × GPU 5.13 ms',
    svg: cpuBubble,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 4\. /,
    title: '加速比 F 的天花板：2× 只在临界点取到',
    svg: speedupBound,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 5\. /,
    title: '两条流的分工：同流提交序 × WAR 栅栏',
    svg: warBarrier,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 3\. /,
    title: 'FutureMap：stash / publish / resolve 的 GPU 流中继',
    svg: futureMapRelay,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 6\. /,
    title: '准入三件事：匹配封顶 / 前缀去重 / 预留余量',
    svg: admissionDedup,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 7\. /,
    title: '负载缩放：边界收窄 × 预算放大 × 延迟器',
    svg: loadScaled,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 9\. /,
    title: '调度层 CPU↔GPU vs 算子层 compute↔comm',
    svg: twoLevelOverlap,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    replacesBlock: 0,
    title: '同 world 双族划分：attention DP × MoE EP',
    svg: dpDualGroup,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    replacesBlock: 1,
    title: 'PD bootstrap：room 撮合（控制面）× RDMA 直写（数据面）',
    svg: pdBootstrap,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    replacesBlock: 2,
    title: 'chunk 流水：传输藏进 forward × 恰好覆盖不重不漏',
    svg: chunkPipeline,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 2\. /,
    title: '亚 MB 小消息：拼延迟不拼带宽 × 选路',
    svg: smallMessage,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 3\. /,
    title: 'EPLB 三件分离：测量 / 决策 / 执行 × 弹性 EP',
    svg: eplbLoop,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 5\. /,
    title: '发送字节：KV 本体主导 × aux 百万分之六',
    svg: sendBytes,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 7\. /,
    title: '都叫 KV：权重存储 vs attention KV 传输',
    svg: nameCollision,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 8\. /,
    title: 'DP controller：四种负载均衡 × 三层 LB',
    svg: dpController,
  },
  {
    dim: 'inference',
    slug: '06-sglang/02-sglang-overlap-scheduler',
    afterHeading: /^## 10\. /,
    title: '同源对照：SGLang / NanoFlow → DeepInfer × 确定性耦合',
    svg: lineageCompare,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 6\. /,
    title: 'mooncake / nixl：同一接口，两个传输引擎',
    svg: backendTwins,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 8\. /,
    title: 'piecewise 引擎侧：切分 × 编译 × 按 size 捕图',
    svg: piecewiseEngine,
  },
  {
    dim: 'inference',
    slug: '06-sglang/03-sglang-distributed-pd',
    afterHeading: /^## 10\. /,
    title: '三条 PD 接口形态：内置协议 / connector / 存储为中心',
    svg: pdThreeRoutes,
  },
];
