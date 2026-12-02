// inference Part 1（01-principles-and-accounting）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+双栏扫读+朱砂 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6（3.5s 前生长完毕）。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性（类选择器 > 表现属性）——
// 显式传 color 时补 inline style 提权，保证朱砂强调真正生效（不改 kit API）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（L 形/回环/折线通道用 path 直写；渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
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

/* ============================================================
 * 1.1 §1（block 0）— 请求全链路 + E2E 分解
 * ============================================================ */
function requestLifecycle() {
  const UID = 'i1a';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '请求全链路：墙钟时间花在哪 —— prompt 1024 / 输出 512 · TTFT 0.5 s · TPOT 30 ms（教学数值）', { size: 12, color: 'var(--ink-soft)' }));

  // TTFT 段面板
  body.push(gradCard(UID, 'panel', 36, 44, 648, 100, '#cbb98d'));
  body.push(cap(52, 64, 'TTFT = t₁ − t_arrival：tokenize + 排队 + prefill（高负载下排队是主项）', { size: 9.5, color: 'var(--ink-faint)' }));
  const mk = (id, x, w, g, stroke, title, sub, mono = false) => {
    body.push(gradCard(UID, g, x, 76, w, 52, stroke, 8));
    body.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="98" text-anchor="middle" font-size="12">${title}</text>`);
    body.push(`<text class="dia-sub${mono ? ' dia-mono' : ''}" x="${x + w / 2}" y="116" text-anchor="middle" font-size="8.5">${sub}</text>`);
    const n = { id, x, y: 76, w, h: 52, right: [x + w, 102], left: [x, 102], top: [x + w / 2, 76], bottom: [x + w / 2, 128] };
    nodes.push(n);
    return n;
  };
  const c1 = mk('c1', 52, 104, 'warm', '#cbb98d', '客户端 HTTP', 'prompt + 采样参数');
  const a1 = mk('a1', 180, 112, 'mid', '#c6c0af', 'API 协议层', '解析 · 鉴权 · 校验');
  const t1 = mk('t1', 316, 104, 'mid', '#c6c0af', 'tokenize', '文本 → token ids', true);
  const q1 = mk('q1', 444, 104, 'cool', '#aebcd2', '排队', 'waiting queue', true);
  const p1 = mk('p1', 572, 104, 'bad', '#cf9d92', 'prefill', '并行前向全部 prompt');
  [[c1, a1], [a1, t1], [t1, q1], [q1, p1]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: i * 0.25, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });

  // 首 token
  body.push(gradCard(UID, 'warm', 572, 160, 104, 26, '#cbb98d', 8));
  body.push(cap(624, 177, '首 token t₁', { mono: true, size: 11, anchor: 'middle' }));
  const ft = { id: 'ft', x: 572, y: 160, w: 104, h: 26, right: [676, 173], left: [572, 173], top: [624, 160], bottom: [624, 186] };
  nodes.push(ft);
  body.push(edge(p1, ft, { nodes, portFrom: p1.bottom, portTo: ft.top, pulse: true, dur: 1, delay: 1.0, uid: UID, eid: 'ft' }));
  body.push(arrowHead(ft.top[0], ft.top[1], 0, 1));

  // decode 段面板
  body.push(gradCard(UID, 'panel', 36, 200, 648, 104, '#aebcd2'));
  body.push(cap(52, 220, 'decode 循环：每步重组 batch（Orca 迭代级调度）—— 步间隔 = TBT', { size: 9.5, color: 'var(--ink-faint)' }));
  const mk2 = (id, x, w, g, stroke, title, sub) => {
    body.push(gradCard(UID, g, x, 232, w, 52, stroke, 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="254" text-anchor="middle" font-size="12">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="272" text-anchor="middle" font-size="8.5">${sub}</text>`);
    const n = { id, x, y: 232, w, h: 52, right: [x + w, 258], left: [x, 258], top: [x + w / 2, 232], bottom: [x + w / 2, 284] };
    nodes.push(n);
    return n;
  };
  const d1 = mk2('d1', 572, 104, 'bad', '#cf9d92', 'decode 循环', '每序列每步 1 token');
  const d2 = mk2('d2', 414, 124, 'mid', '#c6c0af', 'detokenize', '增量 · UTF-8 跨 chunk');
  const d3 = mk2('d3', 250, 130, 'cool', '#aebcd2', '流式返回', 'SSE chunk 逐 token');
  const d4 = mk2('d4', 52, 130, 'warm', '#cbb98d', '客户端', '逐 token 可见');
  [[d1, d2], [d2, d3], [d3, d4]].forEach(([a, b], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.left, portTo: b.right, pulse: true, dur: 1.2, delay: 1.3 + i * 0.25, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(b.right[0], b.right[1], -1, 0));
  });
  const loop = 'M 600 284 V 296 H 648 V 284';
  body.push(`<path class="dia-edge strong" d="${loop}"/>`);
  body.push(easePulse(loop, 2.0, 1.6));
  body.push(arrowHead(648, 284, 0, -1));
  body.push(cap(596, 300, 'iteration 循环', { size: 8.5, anchor: 'end' }));

  body.push(edge(ft, d1, { nodes, portFrom: ft.bottom, portTo: d1.top, pulse: true, dur: 1, delay: 1.15, uid: UID, eid: 'pd' }));
  body.push(arrowHead(d1.top[0], d1.top[1], 0, 1));
  body.push(cap(612, 212, '首 token + 全量 KV cache', { size: 9.5, anchor: 'end' }));

  // E2E 分解条（3% : 97% 按比例）
  body.push(cap(52, 334, 'TTFT 0.5 s（3%）', { size: 9.5 }));
  body.push(cap(365, 334, 'decode 循环 511 × 30 ms = 15.33 s（97%）', { size: 9.5, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="342" width="19" height="18" rx="3" fill="var(--seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="74" y="342" width="582" height="18" rx="3" fill="#c9c4b8"/>`);
  body.push(sunkStrip(370, ['E2E = 0.5 + 511 × 0.03 = 15.83 s —— 长输出请求的延迟主战场在 decode 步时']));
  body.push(cap(36, 414, '短输出 T_out = 8：E2E = 0.71 s、TTFT 占 70% —— agent 负载（长 prompt · 短输出）以 TTFT 为 SLO 主项', { size: 10 }));
  body.push(cap(36, 432, 'SLO 写在百分位上（如 P99 TTFT ≤ 2 s）；均值对长尾不敏感：0.68 s 均值 vs P99 = 5 s', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 446, body, { label: '请求全链路：TTFT 段与 decode 段的数据流，E2E 分解为 TTFT 加 511 个 TBT 间隔' }).svg();
}

/* ============================================================
 * 1.1 §2（afterHeading）— 延迟指标家族 + 均值陷阱
 * ============================================================ */
function latencyMetrics() {
  const UID = 'i1b';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '延迟指标家族：TTFT 管首 token，TPOT / TBT 管逐 token，E2E 是总和', { size: 12, color: 'var(--ink-soft)' }));

  // 时间轴面板
  body.push(gradCard(UID, 'panel', 36, 44, 648, 122, '#cbb98d'));
  body.push(cap(52, 64, '一条请求的时间轴（流式输出；条长为示意，非按数值比例）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(`<line class="dia-edge strong" x1="60" y1="116" x2="660" y2="116"/>`);
  [[80, 't_arrival'], [200, 't₁'], [280, 't₂'], [360, 't₃'], [480, '⋯'], [600, 't_last']].forEach(([x, t]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="111" x2="${x}" y2="121"/>`);
    body.push(cap(x, 134, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(`<rect class="dia-bar dia-bar-seal" x="80" y="98" width="120" height="8" rx="4"/>`);
  body.push(cap(140, 90, 'TTFT = t₁ − t_arrival', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(easePulse('M 80 102 H 200', 0.2, 1.6));
  body.push(`<rect class="dia-bar dia-bar-warm" x="200" y="98" width="80" height="8" rx="4"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="280" y="98" width="80" height="8" rx="4"/>`);
  body.push(cap(240, 90, 'TBT₂', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(320, 90, 'TBT₃', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge" d="M 200 146 h 400"/>`);
  body.push(cap(400, 158, 'TPOT = (t_last − t₁)/(T_out − 1)：511 个间隔的均值 = 30 ms', { mono: true, size: 9, anchor: 'middle' }));

  body.push(cap(36, 188, '端到端 = 各段之和（式 2）：E2E = TTFT + 511 × TPOT = 0.5 + 15.33 = 15.83 s', { size: 10.5 }));

  // 均值陷阱面板
  body.push(gradCard(UID, 'bad', 36, 202, 648, 140, '#cf9d92'));
  body.push(cap(52, 224, '均值陷阱：100 条请求，90 条 TTFT = 0.2 s、10 条 = 5 s（长 prompt 或排队尖刺）', { size: 10.5, weight: '650' }));
  for (let i = 0; i < 50; i++) {
    body.push(`<circle cx="${58 + i * 12}" cy="242" r="3.2" fill="#c9c4b8"/>`);
    const seal = i >= 40;
    body.push(`<circle cx="${58 + i * 12}" cy="258" r="3.2" fill="${seal ? 'var(--seal)' : '#c9c4b8'}"/>`);
  }
  body.push(cap(52, 280, '每点一条请求：灰点 0.2 s × 90 · 朱砂点 5 s × 10', { size: 9, color: 'var(--ink-faint)' }));
  [['均值 0.68 s', 52], ['P50 = P90 = 0.2 s', 210], ['P99 = 5 s', 368], ['均值 = P90 的 3.4 倍', 526]].forEach(([t, x], i) => {
    body.push(gradCard(UID, i === 3 ? 'warm' : 'panel', x, 292, 148, 30, i === 3 ? '#cbb98d' : '#c6c0af', 8));
    body.push(cap(x + 74, 311, t, { mono: true, size: 9.5, anchor: 'middle', color: i === 3 ? 'var(--seal-deep)' : undefined, weight: i === 3 ? '650' : undefined }));
  });

  body.push(sealCallout(354, ['SLO 必须写在百分位上（如 P99 TTFT ≤ 2 s）——写在均值上，长尾可以任意违反而均值不动']));
  body.push(cap(36, 398, 'TPOT 均值还会掩盖 TBT 尖刺：个别间隔从 30 ms 跳到数百 ms，被 511 个间隔平均掉——监控要看 P99 ITL', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 416, 'ITL 与 TBT 同义（vLLM / SGLang 字段名）；DistServe 用 TPOT、DeepInfer 用 TBT——报告写明统计方式', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 430, body, { label: '延迟指标时间轴：TTFT 覆盖到首 token，TBT 是相邻间隔，TPOT 是均值；100 请求均值陷阱点阵与四个统计量' }).svg();
}

/* ============================================================
 * 1.1 §3（afterHeading）— 吞吐守恒 × goodput 定义 × DistServe 实例
 * ============================================================ */
function goodputTriangle() {
  const UID = 'i1c';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '吞吐、延迟、goodput：产能 × 体验 × 体验约束下的有效产能', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 44, 316, 112, '#cbb98d'));
  body.push(cap(52, 66, '命题 1：稳态 decode 吞吐', { size: 11, weight: '650' }));
  body.push(cap(52, 88, 'Θ = B / τ_step', { mono: true, size: 13 }));
  body.push(cap(52, 106, 'B = 32、步时 30 ms → ≈1067 tokens/s', { mono: true, size: 9.5 }));
  body.push(cap(52, 124, '每条序列的 TBT 恰为步时', { size: 9 }));
  body.push(cap(52, 142, '提吞吐只有两条路：增大 B 或压短步时', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 44, 316, 112, '#aebcd2'));
  body.push(cap(384, 66, 'goodput 定义（式 3，DistServe）', { size: 11, weight: '650' }));
  body.push(cap(384, 88, 'G = (1/n_GPU)·max{λ : Attain(λ) ≥ θ}', { mono: true, size: 10 }));
  body.push(cap(384, 106, '两个要件：per-GPU 归一 + SLO 达标率目标', { size: 9.5 }));
  body.push(cap(384, 124, '「达标请求的裸吞吐」不是 goodput', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 142, 'θ 如 90% 或 99%；Attain 同时看 TTFT 与 TPOT', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 178, '增大 B：吞吐 ↑，但步时随 B 涨（每步读 B 份 KV）→ TBT 变差 → 达标率跌破 θ 时 goodput 反而下降', { size: 10 }));

  body.push(cap(36, 202, 'DistServe 13B · A100 · 90% 达标率：PD 分离把每 GPU 可服务请求率翻倍', { size: 10.5, weight: '650' }));
  body.push(cap(170, 223, 'colocate 单卡', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="180" y="212" width="144" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(332, 224, '1.6 rps/GPU', { mono: true, size: 9.5 }));
  body.push(cap(170, 251, '2P+1D（3 卡）', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="180" y="240" width="297" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(485, 252, '3.3 rps/GPU = 2.1×', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(180, 274, '瓶颈取 min：min(2×5.6, 10) = 10 rps ÷ 3 卡 —— 每请求成本降为 1/2.1', { mono: true, size: 9 }));

  body.push(gradCard(UID, 'panel', 36, 290, 648, 62, '#c6c0af'));
  body.push(cap(52, 312, '在线 serving 受 SLO 约束，目标是 goodput；离线批处理无延迟约束，目标是裸吞吐', { size: 10 }));
  body.push(cap(52, 332, 'DeepInfer 生产披露：在线吞吐 ≈ 完全均衡离线基准的 80% —— 拿离线数字承诺在线产能会高估约两成', { size: 10, color: 'var(--seal-deep)' }));

  body.push(sealCallout(364, ['吞吐最大化的操作点 ≠ goodput 最大化的操作点：离线 benchmark 测法与在线 serving 目标一般不重合']));
  body.push(cap(36, 408, 'goodput 直接换算成本：每 GPU 多服务 2.1 倍请求 = 每请求成本降为 1/2.1（定义引文最后一句）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 422, body, { label: '吞吐守恒式与 goodput 定义双卡，DistServe colocate 1.6 对 2P+1D 3.3 rps/GPU 比例条，在线离线 80% 披露' }).svg();
}

/* ============================================================
 * 1.1 §4（afterHeading）— 到达过程 × 两份数据 × workload 形态
 * ============================================================ */
function workloadShapes() {
  const UID = 'i1d';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '到达过程与 workload 形态：何时来、多长、说什么', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 98, '#c6c0af'));
  body.push(cap(52, 64, '到达过程：Poisson 是基线，真实流量有 burst（agent 一个动作触发一串并发调用）', { size: 10 }));
  body.push(`<line class="dia-edge" x1="60" y1="82" x2="420" y2="82"/>`);
  [70, 130, 200, 260, 330, 400].forEach((x) => body.push(`<line class="dia-edge strong" x1="${x}" y1="76" x2="${x}" y2="88"/>`));
  body.push(cap(60, 100, 'Poisson：间隔独立指数分布', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(`<line class="dia-edge" x1="60" y1="118" x2="420" y2="118"/>`);
  [70, 82, 94, 106, 300, 312, 324, 400].forEach((x) => body.push(`<line class="dia-edge strong" x1="${x}" y1="112" x2="${x}" y2="124"/>`));
  body.push(cap(60, 136, 'burst：秒级聚簇，等待按方差因子放大（1.3）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(440, 90, '开环压测固定 request rate', { size: 9 }));
  body.push(cap(440, 108, '闭环压测固定 concurrency', { size: 9 }));
  body.push(cap(440, 126, '两者测的不是同一个量（§5）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 36, 156, 316, 98, '#aebcd2'));
  body.push(cap(52, 178, 'Azure LLM trace（Splitwise 释放）', { size: 11, weight: '650' }));
  body.push(cap(52, 196, '2023-11-11 生产 trace · coding + conversation', { size: 9 }));
  body.push(cap(52, 212, 'TIMESTAMP / ContextTokens / GeneratedTokens', { mono: true, size: 8.5 }));
  body.push(cap(52, 230, '给「何时来、多长」→ 驱动排队仿真（1.3 / 8.2）', { size: 9 }));
  body.push(cap(52, 246, 'CC-BY · 只给尺寸无内容（GDPR）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'warm', 368, 156, 316, 98, '#cbb98d'));
  body.push(cap(384, 178, 'ShareGPT（社区对话数据集）', { size: 11, weight: '650' }));
  body.push(cap(384, 196, 'ShareGPT_V3_unfiltered_cleaned_split.json', { mono: true, size: 8 }));
  body.push(cap(384, 212, 'vLLM / SGLang bench 可直接加载', { size: 9 }));
  body.push(cap(384, 230, '给「说什么」→ 测 tokenize 与 prefix 命中', { size: 9 }));
  body.push(cap(384, 246, '无到达时间字段，不能驱动到达仿真', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 268, 648, 96, '#c6c0af'));
  body.push(cap(52, 290, '长度比决定负载比与 PD 配比（8.2）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 312, 'chatbot', { mono: true, size: 9.5 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="120" y="302" width="120" height="14" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="243" y="302" width="120" height="14" rx="3"/>`);
  body.push(cap(380, 313, '中 prompt · 中输出 · 高前缀复用 → decode 主导', { size: 9 }));
  body.push(cap(52, 340, 'agent', { mono: true, size: 9.5 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="120" y="330" width="240" height="14" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="363" y="330" width="40" height="14" rx="3"/>`);
  body.push(cap(420, 341, '长 prompt · 短输出 · burst → TTFT 主导', { size: 9 }));
  body.push(cap(120, 358, '暖 = prompt（prefill）· 灰 = 输出（decode）；条长为形态示意', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 386, '前缀复用率决定 prefix cache 收益：DeepInfer 生产 agent 流量 72 h TTL、chatbot 7 d TTL 即捕获几乎全部可复用条目（2.2）', { size: 9.5 }));

  return scene(720, 400, body, { label: 'Poisson 与 burst 到达时间轴，Azure trace 与 ShareGPT 互补卡，chatbot 与 agent 长度比条' }).svg();
}

/* ============================================================
 * 1.1 §5（afterHeading）— concurrency ≠ batch + 五陷阱
 * ============================================================ */
function benchmarkTraps() {
  const UID = 'i1e';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'benchmark 五陷阱：测的是什么，先说清楚', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 122, '#cbb98d'));
  // 陷阱 1 = concurrency ≠ batch（正文 §5 五陷阱之首），头panel 挂编号徽标
  body.push(gradCard(UID, 'seal', 52, 50, 24, 24, '#a83228', 6));
  body.push(cap(64, 66, '1', { mono: true, size: 11, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(86, 66, 'concurrency ≠ batch：Little 定律 C = λ·E[E2E] = 2 rps × 8 s = 16 条在途', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'cool', 52, 80, 300, 48, '#aebcd2', 8));
  body.push(cap(202, 100, 'decode batch：8 条（命题 1 的 B）', { size: 9.5, anchor: 'middle' }));
  for (let i = 0; i < 8; i++) body.push(`<rect x="${68 + i * 34}" y="108" width="24" height="12" rx="3" fill="#aebcd2"/>`);
  body.push(gradCard(UID, 'warm', 368, 80, 148, 48, '#cbb98d', 8));
  body.push(cap(442, 100, '排队：4 条', { size: 9.5, anchor: 'middle' }));
  for (let i = 0; i < 4; i++) body.push(`<rect x="${384 + i * 30}" y="108" width="24" height="12" rx="3" fill="#cbb98d"/>`);
  body.push(gradCard(UID, 'mid', 532, 80, 136, 48, '#c6c0af', 8));
  body.push(cap(600, 100, 'prefill：4 条', { size: 9.5, anchor: 'middle' }));
  for (let i = 0; i < 4; i++) body.push(`<rect x="${548 + i * 28}" y="108" width="22" height="12" rx="3" fill="#c6c0af"/>`);
  body.push(cap(52, 152, '「concurrency 16」≠「batch 16」：报告须写明压测形态与实测 batch 分布', { size: 9.5, color: 'var(--seal-deep)' }));

  // 编号 2–5 接续头panel 的陷阱 1，顺序与正文 §5 五陷阱逐一对应
  const traps = [
    ['token 计数方式', 'tokens/s 须声明输出还是输入+输出合计；requests/s 换算依赖平均输出长度'],
    ['warmup', 'CUDA Graph / JIT / KV pool 预热摊进稳态；丢弃前若干样本并声明丢弃量'],
    ['prefix cache 命中污染', '重复 prompt 第二次起 TTFT 骤降、吞吐虚高；测冷启动须禁用或声明命中率'],
    ['离线 ≠ 在线', '离线测产能上界；在线受排队与达标率约束（80% 披露），容量规划须打折'],
  ];
  traps.forEach(([name, desc], i) => {
    const y = 182 + i * 38;
    body.push(gradCard(UID, 'seal', 36, y, 24, 24, '#a83228', 6));
    body.push(cap(48, y + 16, String(i + 2), { mono: true, size: 11, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
    body.push(cap(70, y + 11, name, { size: 10.5, weight: '650' }));
    body.push(cap(70, y + 27, desc, { size: 9, color: 'var(--ink-faint)' }));
  });

  // 工具路径漂移在正文是「坑」callout、不在五陷阱之列 → 无编号脚注
  body.push(sealCallout(336, ['工具路径漂移是另一个坑：sglang.bench_serving 已迁到 sglang.benchmark.serving；genai-perf 后继 aiperf']));
  body.push(sunkStrip(380, ['可复现最低声明集：引擎版本/commit · 硬件 SKU · 数据集版本 · 到达过程 · warmup 丢弃量 · prefix caching 开关'], 26));

  return scene(720, 420, body, { label: '16 条在途请求分为 decode batch 8 条、排队 4 条、prefill 4 条；五陷阱编号 1–5：concurrency ≠ batch、token 计数、warmup、prefix 命中、离线≠在线；工具路径漂移另作无编号坑注' }).svg();
}

/* ============================================================
 * 1.2 §3（block 0）— decode 一个 iteration 的 HBM 流量
 * ============================================================ */
function decodeHbmTraffic() {
  const UID = 'i1f';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'decode 一个 iteration 的 HBM 流量（bf16，8B）：权重读一遍共享，KV 逐序列读全量', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 300, 236, '#cbb98d'));
  body.push(cap(52, 66, 'HBM（每步全读）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'warm', 56, 76, 260, 48, '#cbb98d', 8));
  body.push(`<text class="dia-title dia-mono" x="186" y="96" text-anchor="middle" font-size="12.5">权重 W = 16.1 GB</text>`);
  body.push(`<text class="dia-sub" x="186" y="114" text-anchor="middle" font-size="9.5">bf16 · 全 batch 共享一遍</text>`);
  const W = { id: 'W', x: 56, y: 76, w: 260, h: 48, right: [316, 100], left: [56, 100], top: [186, 76], bottom: [186, 124] };
  nodes.push(W);
  [140, 176, 224].forEach((y, i) => {
    body.push(gradCard(UID, 'cool2', 56, y, 260, 30, '#9fb0c6', 8));
    body.push(cap(186, y + 19, `序列 ${['1', '2', 'B'][i]} · κLT = 0.537 GB`, { mono: true, size: 11, anchor: 'middle' }));
    nodes.push({ id: `kv${i}`, x: 56, y, w: 260, h: 30, right: [316, y + 15], left: [56, y + 15], top: [186, y], bottom: [186, y + 30] });
  });
  body.push(cap(186, 218, '⋯（B 份逐序列独立）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(56, 272, 'κLT = 4096 B × 32 × T（T = 4096）', { mono: true, size: 9.5 }));

  body.push(gradCard(UID, 'cool', 430, 120, 254, 84, '#aebcd2'));
  body.push(`<text class="dia-title" x="557" y="152" text-anchor="middle" font-size="13">decode iteration（B 序列）</text>`);
  body.push(`<text class="dia-sub dia-mono" x="557" y="172" text-anchor="middle" font-size="10">FLOPs = B·f(T)</text>`);
  const C = { id: 'C', x: 430, y: 120, w: 254, h: 84, right: [684, 162], left: [430, 162], top: [557, 120], bottom: [557, 204] };
  nodes.push(C);
  body.push(edge(W, [430, 140], { nodes, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'w' }));
  body.push(arrowHead(430, 140, 1, 0));
  body.push(cap(373, 104, '读一遍 · 共享', { size: 9.5, anchor: 'middle' }));
  [140, 176, 224].forEach((y, i) => {
    body.push(edge(`kv${i}`, [430, 140 + i * 22], { nodes, pulse: true, dur: 1.6, delay: 0.3 + i * 0.2, uid: UID, eid: `k${i}` }));
    body.push(arrowHead(430, 140 + i * 22, 1, 0));
  });
  body.push(cap(390, 262, '读全量 · B 份独立', { size: 9.5 }));
  body.push(cap(557, 224, 'GEMM [B,4096]×[4096,·]', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(557, 240, 'attention 逐序列算', { size: 9, anchor: 'middle' }));

  body.push(cap(140, 308, 'W 16.1 GB', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(420, 308, 'B·κLT = 64 × 0.537 = 34.3 GB', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="52" y="316" width="177" height="18" rx="3" fill="#c9c4b8"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="232" y="316" width="377" height="18" rx="3" fill="var(--seal)"/>`);
  body.push(cap(52, 352, '合计 50.4 GB → 步时下界 ≈ 15.1 ms @ H100 3.35 TB/s（memory-bound）', { mono: true, size: 10 }));
  body.push(cap(52, 370, 'I = B·f(T)/(W + B·κLT) ≈ 21.8 ≪ ridge ≈ 295；Θ ≈ 64/0.0151 ≈ 4240 tokens/s', { mono: true, size: 10 }));
  body.push(cap(52, 388, 'B：64 → 128：步时 15.1 → 25.3 ms、吞吐 4240 → 5060（+19%）—— 凑 batch 收益递减', { size: 10.5 }));

  return scene(720, 400, body, { label: 'decode 每步 HBM 流量：权重读一遍全 batch 共享，KV cache 逐序列读全量，合计 W 加 B 份 κLT' }).svg();
}

/* ============================================================
 * 1.2 §6（block 1）— Wide-EP 布局（e=4、E=8、top-2 示意）
 * ============================================================ */
function wideEpDispatch() {
  const UID = 'i1g';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'Wide-EP 布局（e = 4、E = 8、top-2 示意）：每卡流量 ∝ 1/e，总流量不变', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 250, 44, 220, 48, '#cbb98d'));
  body.push(`<text class="dia-title" x="360" y="64" text-anchor="middle" font-size="13">全局 batch B</text>`);
  body.push(`<text class="dia-sub" x="360" y="82" text-anchor="middle" font-size="9">DP 组 1..4 各 B/4 · attention 逐组本地算</text>`);
  const B = { id: 'B', x: 250, y: 44, w: 220, h: 48, right: [470, 68], left: [250, 68], top: [360, 44], bottom: [360, 92] };
  nodes.push(B);
  body.push(cap(52, 116, '每 token 选 k=2 → Bk 个分配对', { size: 9.5 }));
  body.push(cap(668, 116, 'all-to-all dispatch', { mono: true, size: 9.5, anchor: 'end' }));

  const ranks = [52, 214, 376, 538].map((x, i) => {
    body.push(gradCard(UID, 'cool', x, 140, 140, 64, '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 70}" y="164" text-anchor="middle" font-size="11">rank ${i + 1} · expert ${2 * i + 1},${2 * i + 2}</text>`);
    body.push(`<text class="dia-sub" x="${x + 70}" y="184" text-anchor="middle" font-size="9">各收 Bk/E · 读 2 份权重</text>`);
    const n = { id: `r${i}`, x, y: 140, w: 140, h: 64, right: [x + 140, 172], left: [x, 172], top: [x + 70, 140], bottom: [x + 70, 204] };
    nodes.push(n);
    return n;
  });
  ranks.forEach((r, i) => {
    body.push(edge(B, r, { nodes, portFrom: B.bottom, portTo: r.top, pulse: true, dur: 1.4, delay: i * 0.2, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(r.top[0], r.top[1], 0, 1));
  });

  body.push(gradCard(UID, 'mid', 180, 252, 360, 40, '#c6c0af'));
  body.push(`<text class="dia-title" x="360" y="277" text-anchor="middle" font-size="11.5">all-to-all combine：输出发回原 DP 组加权归约</text>`);
  ranks.forEach((r, i) => {
    body.push(edge(r, [240 + i * 80, 252], { nodes, portFrom: r.bottom, pulse: true, dur: 1.4, delay: 0.9 + i * 0.15, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(240 + i * 80, 252, 0, 1));
  });

  body.push(cap(52, 320, '每卡流量 = (E/e)·W_exp·bytes·L_moe（式 13）；e 卡合计 = E·W_exp·bytes·L_moe —— 与 e 无关', { mono: true, size: 10 }));
  const rows = [
    ['e = 8', 359, '81.7 GB · 24.4 ms', 332],
    ['e = 64', 45, '10.2 GB · 3.05 ms', 350],
    ['e = 128', 22, '5.11 GB · 1.52 ms', 368],
  ];
  rows.forEach(([lab, w, val, y], i) => {
    body.push(cap(52, y + 10, lab, { mono: true, size: 9.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="110" y="${y}" width="${w}" height="12" rx="3" fill="${w > 100 ? '#c9c4b8' : 'var(--seal)'}"/>`);
    body.push(cap(110 + w + 8, y + 10, val, { mono: true, size: 9.5 }));
  });
  body.push(cap(476, 360, '每卡强度 128 FLOP/byte（B=2048 fp8）', { size: 9.5 }));
  body.push(cap(476, 378, '—— 与 e 无关（命题 3）', { size: 9.5 }));
  body.push(cap(52, 396, 'V3 fp8 routed 合计 654 GB；带宽换算仍按 H100 3.35 TB/s（教学设定）—— 强度与流量是两件事', { size: 10 }));

  return scene(720, 408, body, { label: 'Wide-EP：全局 batch 经 all-to-all dispatch 到每卡两个 expert，combine 归约回原 DP 组；每卡流量反比于 e' }).svg();
}

/* ============================================================
 * 1.2 §2（afterHeading）— prefill FLOPs：参数项 + 二次项
 * ============================================================ */
function prefillFlops() {
  const UID = 'i1h';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'prefill FLOPs = 参数项 + 二次项：窗口拉满时 attention 才是算力主项', { size: 12, color: 'var(--ink-soft)' }));

  body.push(sunkStrip(44, ['C_prefill ≈ 2N_act·T + 2L·T²·d_model（式 1）；8B @T=4096：6.14e13 + 4.40e12 = 6.58e13 FLOPs → 66.5 ms @989.5 TFLOPS']));

  body.push(cap(36, 96, '二次项占前向总量的比例（8B，三个长度；每行按该长度总 FLOPs 归一为整条）', { size: 10.5, weight: '650' }));
  const rows = [
    ['T = 4096', 0.067, 106],
    ['T = 32768', 0.36, 146],
    ['T = 131072', 0.70, 186],
  ];
  rows.forEach(([lab, frac, y], i) => {
    body.push(cap(52, y + 16, lab, { mono: true, size: 9.5 }));
    const total = 440, qw = Math.max(2, total * frac);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="150" y="${y}" width="${total - qw}" height="22" rx="3" fill="#c9c4b8"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(0.1 + i * 0.2).toFixed(1)}" x="${150 + total - qw + 3}" y="${y}" width="${qw}" height="22" rx="3" fill="var(--seal)"/>`);
    body.push(cap(606, y + 16, `${Number((frac * 100).toFixed(1))}%`, { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  });
  body.push(cap(150, 228, '灰 = 参数项 2N·T（随 T 线性）', { size: 9 }));
  body.push(cap(400, 228, '朱砂 = attention 二次项（随 T² 涨）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 244, 316, 96, '#cbb98d'));
  body.push(cap(52, 266, '交叉点 T* = N/(L·d_model)', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(52, 286, '8B：T* ≈ 5.3×10⁴ —— 超过它二次项反超', { size: 9.5 }));
  body.push(cap(52, 304, 'V3：T* ≈ 8.4×10⁴（激活参数更大，更晚反超）', { size: 9.5 }));
  body.push(cap(52, 322, 'FlashAttention 不减 FLOPs，只省 score 矩阵访存', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 244, 316, 96, '#aebcd2'));
  body.push(cap(384, 266, 'serving 读数', { size: 11, weight: '650' }));
  body.push(cap(384, 286, '66.5 ms 只是 TTFT 的计算成分，排队与 tokenize 另计', { size: 9.5 }));
  body.push(cap(384, 304, 'prefill 强度 ≈ T = 4096 ≫ ridge 295 → compute-bound', { size: 9.5 }));
  body.push(cap(384, 322, 'chunked prefill 切块后强度降到 chunk 长（4.3）', { size: 9.5 }));

  body.push(sealCallout(352, ['二次项系数 2 来自 causal mask 平均可见长 T/2；不打 mask 的双向场景系数回到 4']));

  return scene(720, 392, body, { label: 'prefill 参数项与二次项构成条：4096 占 6.7%、32768 占 36%、131072 占 70%；交叉点与 serving 读数双卡' }).svg();
}

/* ============================================================
 * 1.2 §4（afterHeading）— 临界 batch 存在条件：I_sat 对 ridge
 * ============================================================ */
function criticalBatch() {
  const UID = 'i1i';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '临界 batch 存在吗？强度饱和上界低于 ridge 时，方程无解', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, 'I_sat(T) = f(T)/(κLT)（式 8）对 H100 ridge ≈ 295（条长 ∝ 强度）', { size: 10.5, weight: '650' }));
  const rows = [
    ['T = 131072（满窗）', 4.9, '4.9 → 临界不存在', 64, true],
    ['T = 4096', 31.9, '31.9 → 临界不存在', 96, true],
    ['T = 256', 451, '451 → B* ≈ 908', 128, false],
    ['T = 128', 898, '898 → B* ≈ 469', 160, false],
  ];
  rows.forEach(([lab, v, val, y, hot], i) => {
    body.push(cap(52, y + 15, lab, { mono: true, size: 9.5 }));
    const w = Math.max(3, v * 0.42);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="200" y="${y}" width="${w}" height="20" rx="3" fill="${hot ? 'var(--seal)' : '#a9bfa9'}"/>`);
    body.push(cap(200 + w + 8, y + 15, val, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(`<line x1="324" y1="56" x2="324" y2="186" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(324, 198, 'ridge ≈ 295', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 216, 316, 100, '#cbb98d'));
  body.push(cap(52, 238, '存在边界 T_c ≈ 393（式 9）', { size: 11, weight: '650' }));
  body.push(cap(52, 258, '上下文超过约 400 token，8B bf16 @H100', { size: 9.5 }));
  body.push(cap(52, 274, 'decode 就没有 compute-bound 临界', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 292, '换 H200（带宽 4.8 TB/s）：T_c ≈ 567，区间变宽', { size: 9.5 }));
  body.push(cap(52, 308, '不是「batch 不够大」，是「临界不存在」', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 216, 316, 100, '#aebcd2'));
  body.push(cap(384, 238, '吞吐上界 = 带宽 ÷ 每 token KV 字节', { size: 11, weight: '650' }));
  body.push(cap(384, 258, '满窗 T=131072：≈195 tokens/s', { mono: true, size: 9.5 }));
  body.push(cap(384, 274, 'T=4096：≈6240 tokens/s', { mono: true, size: 9.5 }));
  body.push(cap(384, 292, '上下文翻倍，上界减半 —— 长上下文贵的带宽侧读数', { size: 9 }));
  body.push(cap(384, 308, '上界与模型 FLOPs 无关、与 B 无关', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 338, '临界不存在 ≠ 凑 batch 无收益：强度从 ≈1 抬向饱和上界，吞吐仍受益，只是永远到不了 ridge', { size: 10 }));
  body.push(cap(36, 358, '容量交叉核对：T=256 的 B*≈908 → KV 30.5 GB + 权重 16 GB = 46.5 GB，H100 80 GB 装得下', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(sealCallout(372, ['B* 是带宽代数的临界，不是调度推荐值——开到 B* 会把 TBT 拖出 SLO（操作点见 1.3）']));
  body.push(cap(36, 416, '权重与 KV 同降 FP8：I_sat 与 R 同翻倍，存在条件不变；KV 单独量化才真正抬高 I_sat 相对 R 的位置（2.3）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 430, body, { label: '四个上下文长度的饱和强度条对 ridge 295 虚线：满窗 4.9 与 4096 的 31.9 低于 ridge 无临界，256 与 128 高于 ridge 有临界；T_c 393 与吞吐上界双卡' }).svg();
}

/* ============================================================
 * 1.2 §5（afterHeading）— MoE 两区间 × 每 expert batch × 强度稀释
 * ============================================================ */
function moeExpertBatch() {
  const UID = 'i1j';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'MoE 两件事：FLOPs 按激活参数计，权重按激活的不同 expert 数读', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 112, '#c6c0af'));
  body.push(cap(52, 66, '权重流量 W_MoE(B) = W_dense + min(Bk, E)·W_exp·bytes·L_moe（式 10）', { mono: true, size: 10 }));
  body.push(`<line class="dia-edge" x1="60" y1="132" x2="400" y2="132"/>`);
  body.push(`<path class="dia-edge strong" d="M 60 132 L 180 86 L 400 86"/>`);
  body.push(easePulse('M 60 132 L 180 86 L 400 86', 0.2, 2.2));
  body.push(`<line x1="180" y1="86" x2="180" y2="132" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 3"/>`);
  body.push(cap(250, 80, '全量 expert 权重 654 GB（fp8）封顶', { mono: true, size: 9, anchor: 'middle' }));
  // 两枚标签都放轴下（y=146），避开升线带（y 86–132）；B=32 标签紧贴虚线右侧
  body.push(cap(60, 146, 'Bk < E：流量随 B 线性涨', { size: 8.5 }));
  body.push(cap(186, 146, 'B = 32（Bk = E）', { mono: true, size: 8.5, anchor: 'start' }));
  body.push(cap(250, 104, 'Bk ≥ E：流量封顶，涨的是 FLOPs', { size: 8.5, anchor: 'middle' }));
  body.push(cap(440, 88, 'V3：B=8 → 至多 64 expert 激活', { size: 9 }));
  body.push(cap(440, 104, 'routed 流量 ≈163 GB（全量的 1/4）', { size: 9 }));
  body.push(cap(440, 120, '每 expert ≈1 token → GEMV，强度 ≈2', { size: 9 }));
  body.push(cap(440, 136, 'FLOPs 按 37B 计、权重按 654 GB 读', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 172, 316, 112, '#cbb98d'));
  body.push(cap(52, 194, '每 expert batch = Bk/E（式 11）', { size: 11, weight: '650' }));
  body.push(cap(52, 214, '与 EP 度 e 无关：放置是存储侧，路由是计算侧', { size: 9.5 }));
  body.push(cap(52, 232, 'V3：k=8、E=256 → B/32；B=1024 时每 expert 32 token', { size: 9 }));
  body.push(cap(52, 250, 'V4.1：k=6、E=384 → B/64；B=2048 时同样 32', { size: 9 }));
  body.push(cap(52, 268, '稀释因子翻倍 → 凑同样每 expert batch 要翻倍全局 B', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 368, 172, 316, 112, '#aebcd2'));
  body.push(cap(384, 194, '强度稀释 k/E（式 12）', { size: 11, weight: '650' }));
  body.push(cap(384, 214, 'I_exp = 2Bk/(E·bytes)：V3 稀释 1/32、V4.1 1/64', { size: 9 }));
  body.push(cap(384, 232, 'B=1024 → I_exp = 64 ≪ FP8 ridge 591', { mono: true, size: 9 }));
  body.push(cap(384, 250, '进 compute-bound 需 B ≈ 9452（近万全局 batch）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 268, '这就是 MoE serving 必须开大 DP 组的原因', { size: 9 }));

  body.push(gradCard(UID, 'panel', 36, 300, 648, 64, '#cbb98d'));
  body.push(cap(52, 322, '对账：「Increasing EP raises arithmetic intensity」（DeepInfer doc）', { size: 10, weight: '650' }));
  body.push(cap(52, 342, 'EP 本身不改强度（命题 2）；#DP=#EP 耦合扩张把全局 B 随 e 线性放大，才抬强度', { size: 9.5 }));
  body.push(cap(52, 358, '生产取值：prefill EP2–8 / DP2–8；decode EP64–128 Wide-EP（每卡流量见 §6 图）', { size: 9 }));

  body.push(sealCallout(376, ['两个前提缺一不可：全局 batch（不是单 DP 组本地）+ 均衡路由（热 expert 实收可远超均值，尾延迟由最慢卡定）']));

  return scene(720, 416, body, { label: 'MoE 权重流量先线性后封顶 654 GB 曲线，每 expert batch Bk/E 与强度稀释双卡，EP 耦合扩全局 batch 的对账注' }).svg();
}

/* ============================================================
 * 1.3 §2（block 0）— roofline 与两阶段定位（示意，非按数值比例）
 * ============================================================ */
function roofline() {
  const UID = 'i1k';
  const body = [];
  body.push(gradDefs(UID, [['area', '#e9edf2', '#f7edde'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'roofline：可达上限 = min(F_peak, I·β) —— decode 落左斜线、prefill 落右平台（示意，非按数值比例）', { size: 12, color: 'var(--ink-soft)' }));

  // roof 之下区域淡渐变填充（视觉层级：roof 主链路最重）
  body.push(`<path d="M 90 288 L 330 96 L 668 96 L 668 288 Z" fill="url(#${UID}-area)" opacity="0.5"/>`);

  // 坐标轴
  body.push(`<line class="dia-edge strong" x1="90" y1="288" x2="90" y2="56"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="288" x2="668" y2="288"/>`);
  body.push(arrowHead(90, 56, 0, -1));
  body.push(arrowHead(668, 288, 1, 0));
  body.push(cap(90, 48, '可达吞吐上限', { size: 10, anchor: 'middle' }));
  body.push(cap(668, 304, 'I（FLOP/字节）', { size: 10, anchor: 'end' }));

  // roofline：斜线 + 平台
  body.push(`<path class="dia-edge strong" d="M 90 288 L 330 96 L 668 96"/>`);
  body.push(`<line class="dia-edge dash" x1="330" y1="96" x2="330" y2="288"/>`);
  body.push(cap(330, 304, 'R = F_peak/β ≈ 295', { mono: true, size: 9.5, anchor: 'middle' }));
  body.push(cap(500, 84, 'F_peak = 989.5 TFLOPS（BF16 dense · compute-bound 平台）', { size: 9.5, anchor: 'middle' }));
  body.push(cap(100, 150, '斜率 = β = 3.35 TB/s', { mono: true, size: 9.5 }));
  body.push(cap(100, 166, 'memory-bound 斜线', { size: 9.5 }));

  // decode：强度被饱和上界封顶（脉冲沿斜线推进到 I_sat 即止）
  body.push(`<line class="dia-edge dash" x1="150" y1="288" x2="150" y2="240"/>`);
  body.push(cap(146, 232, 'I_sat ≈ 34', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="102" cy="278" r="4.5" fill="var(--seal)"/></g>`);
  const push = 'M 90 288 L 150 240';
  body.push(easePulse(push, 0, 2.2));
  body.push(cap(96, 320, 'decode：I ≈ 1–34（T=4096 饱和 ≈34）—— 带宽决定', { size: 9.5 }));

  // prefill：右平台
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="520" cy="96" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(520, 116, 'prefill：I ≈ T_p = 4096 ≫ R —— 算力决定', { size: 9.5, anchor: 'middle' }));

  body.push(cap(36, 344, '凑 batch 只把强度从 ≈1 抬向饱和上界（脉冲所示），永远跨不过 ridge：T_c ≈ 393（1.2 命题 1）', { size: 10.5 }));
  body.push(cap(36, 362, '换卡对 decode 的收益几乎全来自带宽项：H200 β = 4.8 TB/s → R ≈ 206；B200 算力带宽同比放大 → R ≈ 292', { size: 10.5 }));

  return scene(720, 372, body, { label: 'roofline：memory-bound 斜线与 compute-bound 平台，decode 强度被饱和上界封顶在 ridge 左侧，prefill 在右平台' }).svg();
}

/* ============================================================
 * 1.3 §4（afterHeading）— batch 三方权衡：X(B) 饱和 × TPOT(B) 仿射 × SLO 操作点
 * 原文：X(32)≈3225、X(64)≈4252、饱和 β/K≈6240；TPOT(32)=9.92、TPOT(64)=15.05 ms；
 * τ=10 ms → B_max≈32.5 取 32；KV 容量上限 ≈119；三卡对照 59/5949、113/11351
 * ============================================================ */
function batchTradeoff() {
  const UID = 'i1l';
  const body = [];
  body.push(gradDefs(UID, [['area', '#eef1f4', '#f7edde'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'batch 三方权衡（8B / H100，T = 4096）：X(B) 饱和、TPOT(B) 仿射增 —— 操作点被 SLO 夹出', { size: 12, color: 'var(--ink-soft)' }));

  // 坐标轴（B：0..128 → x 90..660）
  body.push(`<line class="dia-edge strong" x1="90" y1="268" x2="660" y2="268"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="268" x2="90" y2="60"/>`);
  body.push(arrowHead(660, 268, 1, 0));
  body.push(arrowHead(90, 60, 0, -1));
  // 双轴：左 token/s（X 曲线）、右 ms（TPOT 线）
  body.push(`<line class="dia-edge" x1="660" y1="268" x2="660" y2="60"/>`);
  body.push(cap(84, 64, 'token/s', { mono: true, size: 8, anchor: 'end' }));
  body.push(cap(666, 64, 'ms', { mono: true, size: 8 }));
  [[268, '0'], [196, '10'], [124, '20']].forEach(([y, t]) => {
    body.push(`<line class="dia-edge" x1="655" y1="${y}" x2="665" y2="${y}"/>`);
    body.push(cap(666, y + 3, t, { mono: true, size: 8 }));
  });
  [[90, '0'], [232, '32'], [375, '64'], [660, '128']].forEach(([x, t]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="263" x2="${x}" y2="273"/>`);
    body.push(cap(x, 284, t, { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(cap(90, 298, 'B（decode batch）→', { size: 9.5 }));

  // X 曲线下淡填充 + 饱和渐近线 + X(B) 曲线（ink）
  const xc = 'M 90 268 C 140 226, 180 196, 232 178 C 284 160, 320 154, 375 149 C 450 141, 560 131, 660 126';
  body.push(`<path d="${xc} L 660 268 L 90 268 Z" fill="url(#${UID}-area)" opacity="0.45"/>`);
  body.push(`<line class="dia-edge dash" x1="90" y1="93" x2="660" y2="93"/>`);
  body.push(cap(94, 87, '饱和 β/K ≈ 6240 token/s', { mono: true, size: 9 }));
  body.push(`<path class="dia-edge strong" d="${xc}"/>`);
  body.push(easePulse(xc, 0, 3));
  body.push(cap(150, 246, 'X(B) = βB/(W+BK)', { mono: true, size: 9 }));

  // TPOT(B) 仿射线（seal）+ SLO τ=10ms
  body.push(`<path d="M 90 233.5 L 660 85.8" fill="none" stroke="var(--seal)" stroke-width="1.6"/>`);
  body.push(cap(300, 222, 'TPOT(B) = (W+BK)/β', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(`<line x1="90" y1="196" x2="660" y2="196" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(94, 190, 'TPOT SLO τ = 10 ms', { size: 9, color: 'var(--seal-deep)' }));

  // 操作点 B=32（SLO 与容量两上限的较小者）
  body.push(`<line class="dia-edge dash" x1="235" y1="196" x2="235" y2="268"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="232" cy="178" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(243, 208, '操作点 B=32', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(300, 240, 'X≈3225 · TPOT 9.92 ms', { mono: true, size: 9 }));
  // B=64 对照点
  body.push(`<circle cx="375" cy="149" r="3.5" fill="var(--ink)"/>`);
  body.push(cap(381, 170, 'B=64：X≈4252（+32%）', { mono: true, size: 9 }));
  body.push(cap(381, 184, 'TPOT 15.05 ms 越 SLO', { size: 9, color: 'var(--seal-deep)' }));
  // KV 容量上限
  body.push(`<line class="dia-edge dash" x1="620" y1="100" x2="620" y2="268"/>`);
  body.push(cap(620, 298, '容量上限 ≈119', { size: 9, anchor: 'middle' }));

  body.push(cap(36, 330, 'B_max = (βτ−W)/K ≈ 32.5 → 取 32；操作点 = min(TPOT SLO 上限, KV 容量上限)，再叠 ρ 余量（§5）', { size: 10.5 }));
  body.push(cap(36, 348, '同 τ = 10 ms 换卡：H200 B_max≈59 · X≈5949；B200 B_max≈113 · X≈11351 —— 带宽升级定量兑现', { size: 10.5 }));
  body.push(cap(36, 366, 'static batching 第三曲线：TTFT 排队 ≈ C(B)/2 随 B 单调增；continuous batching 消去 head-of-line（4.1）', { size: 10 }));

  return scene(720, 380, body, { label: 'batch 三方权衡：吞吐曲线饱和于 β/K，TPOT 仿射增，TPOT SLO 与 KV 容量夹出操作点 B=32' }).svg();
}

/* ============================================================
 * 1.3 §3（afterHeading）— Ascend 950 逐字披露 × scale-up domain 三级
 * ============================================================ */
function ascendDomain() {
  const UID = 'i1m';
  const body = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'Ascend 950 与 scale-up domain：官方披露逐字引，定义未注明就不推定', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 44, 316, 100, '#cbb98d'));
  body.push(cap(52, 66, '950PR · prefill + 推荐', { size: 12, weight: '650' }));
  body.push(cap(52, 86, '最大 128 GB · 1.6 TB/s（HiBL 1.0）', { mono: true, size: 10 }));
  body.push(cap(52, 104, '2026Q1 上市 · hiascend 官方页逐字披露', { size: 9 }));
  body.push(cap(52, 122, '算力 1 PF FP8 / 2 PF MXFP4：dense/sparse 未注明', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 138, '「最大支持1784TFLOPS」精度未注明，只可逐字引', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 44, 316, 100, '#aebcd2'));
  body.push(cap(384, 66, '950DT · decode + 训练', { size: 12, weight: '650' }));
  body.push(cap(384, 86, '144 GB · 4 TB/s（HiZQ 2.0）', { mono: true, size: 10 }));
  body.push(cap(384, 104, '2026Q4 上市 · keynote 逐字披露', { size: 9 }));
  body.push(cap(384, 122, '同 Ascend 950 Die · SIMD+SIMT 混合架构', { size: 9 }));
  body.push(cap(384, 138, '互联 2 TB/s（910C 的 2.5 倍）· 访存粒度 512B→128B', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(156, [
    '坑：「1 PF FP8」与 B200「4500 TFLOPS FP8 dense」不可同表比大小——前者定义未注明，两者不可通约',
    'Atlas 350 卡级媒体数（1.56 PF FP4 / 112 GB / 1.4 TB/s / 600 W）不作事实来源，本章只用芯片级官方数',
  ], 42));

  body.push(cap(36, 222, 'scale-up domain：域内高带宽紧耦合互联，可近似视为单一超大加速器（域外走 RDMA，低一个量级）', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'cool2', 36, 234, 200, 92, '#9fb0c6'));
  body.push(cap(52, 256, 'H100/H200 HGX', { size: 11, weight: '650' }));
  body.push(cap(52, 274, '8 卡 NVLink4 域', { size: 9.5 }));
  body.push(cap(52, 294, '900 GB/s', { mono: true, size: 12 }));
  body.push(cap(52, 312, '典型单机域', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 252, 234, 200, 92, '#aebcd2'));
  body.push(cap(268, 256, 'GB200 NVL72', { size: 11, weight: '650' }));
  body.push(cap(268, 274, '72 GPU 单 NVLink 域', { size: 9.5 }));
  body.push(cap(268, 294, '130 TB/s 合计', { mono: true, size: 12 }));
  body.push(cap(268, 312, 'NVLink5 1.8 TB/s/卡', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'warm', 468, 234, 216, 92, '#cbb98d'));
  body.push(cap(484, 256, 'Atlas 950 SuperPoD', { size: 11, weight: '650' }));
  body.push(cap(484, 274, '8192 × 950DT（灵衢）', { size: 9.5 }));
  body.push(cap(484, 294, '16 PB/s 互联', { mono: true, size: 12 }));
  body.push(cap(484, 312, '8 EFLOPS FP8 / 16 EFLOPS FP4', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 348, 'Wide-EP 的经济上限受域大小约束：域内 all-to-all 走 NVLink/灵衢，跨域走 RDMA——域越大，expert 越能摊开（1.2 / 7.4 / 8.1）', { size: 9.5 }));
  body.push(cap(36, 368, '互联硬件与拓扑细节归 gpu 7.1 / 10.1；灵衢非 NVIDIA，只引规格事实，不做微架构展开', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: 'Ascend 950PR 与 950DT 规格卡及定义未注明警示，scale-up domain 三级：HGX 8 卡 900 GB/s、NVL72 72 卡 130 TB/s、SuperPoD 8192 卡 16 PB/s' }).svg();
}

/* ============================================================
 * 1.3 §5（afterHeading）— 排队延迟爆炸曲线 × Kingman × 余量规则
 * ============================================================ */
function queueExplosion() {
  const UID = 'i1n';
  const body = [];
  body.push(gradDefs(UID, [['area', '#f8ebe6', '#f7edde'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '排队延迟在利用率逼近 1 时爆炸：1/(1−ρ) 是极点，不是线性恶化', { size: 12, color: 'var(--ink-soft)' }));

  // 曲线面板：W_soj = 0.1/(1−ρ)，μ=10；x=90+570ρ，y=268−45·W
  body.push(cap(90, 52, 'M/M/1：μ = 10 req/s，W_soj = 1/(μ−λ)（式 8）', { mono: true, size: 9.5 }));
  const pts = [[0, 0.1], [0.3, 0.143], [0.5, 0.2], [0.7, 0.333], [0.8, 0.5], [0.85, 0.667], [0.9, 1], [0.92, 1.25], [0.95, 2], [0.96, 2.5], [0.97, 3.33], [0.975, 4]];
  let d = '';
  pts.forEach(([r, w], i) => {
    const x = (90 + 570 * r).toFixed(1), y = (268 - 45 * w).toFixed(1);
    d += (i === 0 ? 'M ' : ' L ') + x + ' ' + y;
  });
  body.push(`<path d="${d} L 645.8 268 L 90 268 Z" fill="url(#${UID}-area)" opacity="0.4"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="268" x2="90" y2="60"/>`);
  body.push(`<line class="dia-edge strong" x1="90" y1="268" x2="660" y2="268"/>`);
  body.push(arrowHead(90, 60, 0, -1));
  body.push(arrowHead(660, 268, 1, 0));
  body.push(`<path class="dia-edge strong" d="${d}"/>`);
  body.push(easePulse(d, 0.2, 2.6));
  [[0.5, '0.5'], [1, '1'], [2, '2'], [4, '4']].forEach(([w, t]) => {
    const y = 268 - 45 * w;
    body.push(`<line class="dia-edge" x1="85" y1="${y}" x2="90" y2="${y}"/>`);
    body.push(cap(82, y + 3, t, { mono: true, size: 8, anchor: 'end' }));
  });
  [[0, '0'], [0.5, '0.5'], [0.8, '0.8'], [0.95, '0.95'], [1, '1']].forEach(([r, t]) => {
    const x = 90 + 570 * r;
    body.push(`<line class="dia-edge" x1="${x}" y1="263" x2="${x}" y2="273"/>`);
    body.push(cap(x, 284, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(84, 64, 'W_soj（s）', { size: 9, anchor: 'end' }));
  body.push(cap(36, 298, '利用率 ρ = λ/μ →', { size: 9.5 }));
  body.push(`<line x1="660" y1="268" x2="660" y2="70" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(656, 66, 'ρ → 1：W → ∞', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="546" cy="245.5" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(538, 240, 'ρ = 0.8 → 0.5 s', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="631.5" cy="178" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(623, 172, 'ρ = 0.95 → 2 s（翻 4 倍）', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'warm', 36, 316, 316, 88, '#cbb98d'));
  body.push(cap(52, 338, 'Kingman VUT：方差直乘（式 10）', { size: 11, weight: '650' }));
  body.push(cap(52, 356, 'c_a²=1、c_s²=4 → 因子 (1+4)/2 = 2.5', { mono: true, size: 9.5 }));
  body.push(cap(52, 372, 'ρ=0.8：W_q 0.4 → 1.0 s', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 390, '重尾长度分布的代价定量可见', { size: 9 }));

  body.push(gradCard(UID, 'cool', 368, 316, 316, 88, '#aebcd2'));
  body.push(cap(384, 338, '余量规则（式 11）：ρ ≤ q/(q+E[S])', { size: 11, weight: '650' }));
  body.push(cap(384, 356, 'q=0.4 s、E[S]=0.1 s → ρ ≤ 0.8（留 20%）', { size: 9 }));
  body.push(cap(384, 372, 'q=0.1 s → ρ ≤ 0.5，余量翻倍', { size: 9 }));
  body.push(cap(384, 390, 'SLO 越紧 → 单卡请求率越低 → 成本越高（9.1）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 424, 'M/M/1 是直觉基线：continuous batching 的 μ 随队列状态变（式 4），生产用实测曲线 + Kingman 修正', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 438, body, { label: 'M/M/1 逗留时间随利用率爆炸曲线：0.8 时 0.5 秒、0.95 时 2 秒、趋近 1 发散；Kingman 方差因子 2.5 与排队预算余量规则双卡' }).svg();
}

/* ============================================================
 * 1.3 §6（afterHeading）— 三约束夹出操作点 × 两个目标不重合
 * ============================================================ */
function sloOperatingPoint() {
  const UID = 'i1o';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'SLO 操作点：三条约束夹出可行域，goodput 最优 ≠ 吞吐最优', { size: 12, color: 'var(--ink-soft)' }));

  const cons = [
    ['cool', '#aebcd2', 44, 'TPOT SLO：TPOT(B) ≤ τ → B ≤ 32（式 6，τ=10 ms）'],
    ['warm', '#cbb98d', 100, 'KV 容量：B·K + W ≤ 80 GB → B ≤ 119'],
    ['mid', '#c6c0af', 156, '排队余量：ρ = λ/μ(B) < 1 且留余量（式 11）'],
  ];
  cons.forEach(([g, stroke, y, t], i) => {
    body.push(gradCard(UID, g, 36, y, 300, 44, stroke, 8));
    body.push(cap(52, y + 27, t, { size: 9.5 }));
    nodes.push({ id: `c${i}`, x: 36, y, w: 300, h: 44, right: [336, y + 22], left: [36, y + 22], top: [186, y], bottom: [186, y + 44] });
  });
  body.push(gradCard(UID, 'ok', 430, 100, 254, 84, '#a9bfa9'));
  body.push(`<text class="dia-title" x="557" y="130" text-anchor="middle" font-size="13">可行操作点</text>`);
  body.push(`<text class="dia-sub dia-mono" x="557" y="150" text-anchor="middle" font-size="10">B = 32 · X ≈ 3225 token/s</text>`);
  body.push(`<text class="dia-sub" x="557" y="168" text-anchor="middle" font-size="9">再叠 goodput 考量选 B 与实例数</text>`);
  const op = { id: 'op', x: 430, y: 100, w: 254, h: 84, right: [684, 142], left: [430, 142], top: [557, 100], bottom: [557, 184] };
  nodes.push(op);
  cons.forEach((_, i) => {
    body.push(edge(`c${i}`, op, { nodes, pulse: true, dur: 1.4, delay: i * 0.3, uid: UID, eid: `e${i}` }));
    body.push(arrowHead(op.left[0], op.left[1], 1, 0));
  });

  body.push(cap(36, 224, '两个目标一般不重合', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'bad', 36, 236, 316, 76, '#cf9d92'));
  body.push(cap(52, 258, '吞吐最大化', { size: 11.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 278, 'B 推到饱和附近 → TPOT 早已越限', { size: 9.5 }));
  body.push(cap(52, 296, 'attainment 崩塌 → goodput 反而下降', { size: 9.5 }));
  body.push(gradCard(UID, 'ok', 368, 236, 316, 76, '#a9bfa9'));
  body.push(cap(384, 258, 'goodput 最大化', { size: 11.5, weight: '650' }));
  body.push(cap(384, 278, 'B 压在 B_max 下、ρ 压在极点下', { size: 9.5 }));
  body.push(cap(384, 296, 'μ(B) = X(B)/T_out：服务率随 batch 变', { size: 9.5 }));

  body.push(sunkStrip(328, [
    'DistServe 实证（13B · A100 · 90% 达标）：colocate 1.6 rps → 2P+1D 3.3 rps/GPU（2.1×）',
    '机制：分离后 prefill / decode 各自按操作点独立优化，两阶段 SLO 不再互相拖累（8.2）',
  ], 42));
  body.push(cap(36, 390, '本章给出操作点的数学（式 6 + 排队约束）；容量与成本完整算例归 9.1', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'TPOT SLO、KV 容量、排队余量三约束汇入可行操作点 B=32；吞吐最大化与 goodput 最大化对照，DistServe 2.1 倍实证' }).svg();
}

/* ============================================================
 * 1.4 §3（block 0）— logits processor 链（顺序是语义）
 * ============================================================ */
function processorChain() {
  const UID = 'i1p';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'logits processor 链（B 条序列并行，每行独立）：顺序是语义的一部分', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    ['n1', 56, 'warm', '#cbb98d', 'logits z [B, V]'],
    ['n2', 122, 'warm', '#cbb98d', "z' [B, V]"],
    ['n3', 188, 'mid', '#c6c0af', "z'/τ [B, V]"],
    ['n4', 254, 'cool', '#aebcd2', 'masked [B, V]'],
    ['n5', 320, 'cool2', '#9fb0c6', 'p [B, V]'],
    ['n6', 386, 'bad', '#cf9d92', 'token id [B]'],
  ].map(([id, y, g, stroke, title]) => {
    body.push(gradCard(UID, g, 110, y, 160, 40, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="190" y="${y + 25}" text-anchor="middle" font-size="12.5">${title}</text>`);
    const n = { id, x: 110, y, w: 160, h: 40, right: [270, y + 20], left: [110, y + 20], top: [190, y], bottom: [190, y + 40] };
    nodes.push(n);
    return n;
  });
  for (let i = 0; i < 5; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, portFrom: chain[i].bottom, portTo: chain[i + 1].top, pulse: true, dur: 1.1, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].top[0], chain[i + 1].top[1], 0, 1));
  }
  // 变换名贴左缘
  [['penalty 式(5)(6)', 112, 9.5], ['÷ τ 式(1)', 178, 9.5], ['mask→−∞ 式(2)(4)', 244, 9], ['log_softmax 式(7)', 306, 9.5], ['+ 再归一化 式(3)', 320, 9.5], ['Gumbel-max 式(8)', 376, 9.5]].forEach(([t, y, sz]) => {
    body.push(cap(100, y, t, { mono: true, size: sz, anchor: 'end' }));
  });

  // 右栏注记（与各级对齐）
  body.push(cap(300, 100, 'repetition 乘性 (5) / frequency·presence 加性 (6)', { size: 9.5 }));
  body.push(cap(300, 114, '两者不可交换（命题 2）—— 链顺序改变输出', { size: 9.5 }));
  body.push(cap(300, 166, 'τ < 1 锐化 · τ > 1 平坦 · τ → 0 = greedy（式 1）', { size: 9.5 }));
  body.push(cap(300, 232, 'top-k / top-p / min-p / grammar mask：非法位 → −∞', { size: 9.5 }));
  body.push(cap(300, 246, 'grammar：自动机状态 s → 合法集 A(s)（§5 命题 5）', { size: 9.5 }));
  body.push(cap(300, 298, '减 max：exp 参数 ≤ 0 不溢出（式 7，z=[1000,1001,999]）', { size: 9.5 }));
  body.push(cap(300, 312, '截断再归一化：核内和 = 1、被截位 = 0（式 3）', { size: 9.5 }));
  body.push(cap(300, 364, 'argmax(z/τ + g)，g ~ Gumbel(0,1) ≡ categorical', { size: 9.5 }));
  body.push(cap(300, 378, '无需全词表 softmax —— fused sampling kernel 的依据', { size: 9.5 }));

  // Gumbel 噪声芯片喂入采样边
  body.push(gradCard(UID, 'warm', 300, 398, 150, 28, '#cbb98d', 8));
  body.push(cap(375, 416, 'g ~ Gumbel(0,1)', { mono: true, size: 10.5, anchor: 'middle' }));
  const g = { id: 'g', x: 300, y: 398, w: 150, h: 28, right: [450, 412], left: [300, 412], top: [375, 398], bottom: [375, 426] };
  nodes.push(g);
  body.push(edge(g, chain[5], { nodes, portFrom: g.left, portTo: chain[5].right, pulse: true, dur: 1.2, delay: 1.5, dash: true, uid: UID, eid: 'g' }));
  body.push(arrowHead(chain[5].right[0], chain[5].right[1], -1, 0));
  body.push(cap(460, 416, '噪声逐 token 独立', { size: 9 }));

  return scene(720, 452, body, { label: 'logits processor 链：penalty、温度、截断 mask、log_softmax 再归一化、Gumbel-max 采样逐级变换' }).svg();
}

/* ============================================================
 * 1.4 §2（afterHeading）— top-p 截断与再归一化（玩具分布）+ min-p 对照
 * 原文：p=[0.4,0.25,0.15,0.12,0.08]、C=[0.4,0.65,0.80,0.92,1.0]、p_th=0.8 → j*=3；
 * p'=[0.5,0.3125,0.1875,0,0]；min-p η=0.3 → 阈 0.12 保留 4 个、核质量 0.92
 * ============================================================ */
function topPNucleus() {
  const UID = 'i1q';
  const body = [];
  body.push(defsAll(UID));
  const P = [0.4, 0.25, 0.15, 0.12, 0.08];
  const C = [0.4, 0.65, 0.8, 0.92, 1.0];
  const XS = [70, 140, 210, 280, 350];
  const base = 168, sc = 120;

  body.push(cap(36, 26, '截断采样玩具例 p = [0.4, 0.25, 0.15, 0.12, 0.08]：核怎么选、怎么再归一化', { size: 12, color: 'var(--ink-soft)' }));

  /* ---- top-p 面板 ---- */
  body.push(gradCard(UID, 'panel', 36, 40, 430, 160, '#cbb98d'));
  body.push(cap(52, 62, 'top-p（p_th = 0.8）', { size: 10.5, weight: '650' }));
  P.forEach((p, i) => {
    const h = p * sc;
    const tone = i < 3 ? 'var(--seal)' : '#c9c4b8';
    body.push(`<g class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}"><rect x="${XS[i]}" y="${base - h}" width="50" height="${h}" rx="3" fill="${tone}"/></g>`);
    body.push(cap(XS[i] + 25, 182, String(p), { mono: true, size: 9, anchor: 'middle' }));
  });
  // 累积阶梯线（与概率同轴）
  const pts = XS.map((x, i) => [x + 25, base - C[i] * sc]);
  let d = `M ${pts[0][0]} ${pts[0][1]}`;
  for (let i = 1; i < 5; i++) d += ` L ${pts[i][0]} ${pts[i - 1][1]} L ${pts[i][0]} ${pts[i][1]}`;
  body.push(`<path class="dia-edge strong" d="${d}"/>`);
  body.push(easePulse(d, 0.2, 2.4));
  body.push(cap(pts[0][0], pts[0][1] - 8, '0.4', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(pts[1][0], pts[1][1] - 8, '0.65', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(pts[2][0] + 6, pts[2][1] + 12, '0.80', { mono: true, size: 8.5 }));
  body.push(`<line x1="60" y1="72" x2="440" y2="72" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(440, 66, 'p_th = 0.8', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(235, 196, 'j* = 3：C = [0.4, 0.65, 0.80, 0.92, 1.0]，C₃ 首达阈 · 含跨阈 token', { size: 9, anchor: 'middle' }));

  /* ---- 再归一化行 ---- */
  body.push(cap(52, 224, '再归一化（式 3）：p′ = p / 0.8（核内）· 被截位 = 0 —— 和为 1、核内相对比例不变', { size: 10 }));
  const PR = [0.5, 0.3125, 0.1875, 0, 0];
  PR.forEach((p, i) => {
    if (p > 0) {
      const h = p * sc;
      body.push(`<rect x="${XS[i]}" y="${286 - h}" width="50" height="${h}" rx="3" fill="var(--seal)"/>`);
    } else {
      body.push(`<rect x="${XS[i]}" y="280" width="50" height="6" rx="3" fill="none" stroke="var(--rule)" stroke-dasharray="2 3"/>`);
    }
    body.push(cap(XS[i] + 25, 300, String(p), { mono: true, size: 9, anchor: 'middle' }));
  });

  /* ---- min-p 对照面板 ---- */
  body.push(gradCard(UID, 'panel', 486, 40, 198, 160, '#aebcd2'));
  body.push(cap(502, 62, 'min-p（η = 0.3）', { size: 10.5, weight: '650' }));
  const MX = [502, 538, 574, 610, 646];
  P.forEach((p, i) => {
    const h = p * sc;
    body.push(`<g class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}"><rect x="${MX[i]}" y="${base - h}" width="28" height="${h}" rx="3" fill="${i < 4 ? 'var(--seal)' : '#c9c4b8'}"/></g>`);
  });
  body.push(`<line x1="500" y1="153.6" x2="676" y2="153.6" stroke="var(--seal)" stroke-width="1.1" stroke-dasharray="5 5"/>`);
  body.push(cap(676, 148, 'η·p_max = 0.12', { mono: true, size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(585, 196, '砍 0.08 · 核质量 0.92', { size: 8.5, anchor: 'middle' }));
  body.push(cap(585, 224, 'p′ ≈ [0.435, 0.272,', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(585, 238, '0.163, 0.130, 0]', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(585, 262, '按相对峰值切：分布越尖核越小', { size: 8.5, anchor: 'middle' }));
  body.push(cap(585, 276, '同分布上比 top-p 更宽松', { size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 330, 'top-k：核大小固定 —— 尖分布仍强留 k 个（含坏 token）、平分布砍太多（结构性缺陷）；top-p / min-p 核随分布自适应', { size: 10 }));

  return scene(720, 344, body, { label: 'top-p 截断：累积质量阶梯首达 0.8 取前三 token 为核，再归一化；min-p 按相对峰值阈值保留四个' }).svg();
}

/* ============================================================
 * 1.4 §4（afterHeading）— beam 长度归一化 × KV 写时复制
 * ============================================================ */
function beamCow() {
  const UID = 'i1r';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'beam search：长度归一化去掉短偏置，KV 共享靠写时复制', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 130, '#c6c0af'));
  body.push(cap(52, 66, '两条候选：A 长 2、累计 log p = −1.5；B 长 10、累计 log p = −6.0', { size: 10 }));
  body.push(cap(52, 97, '原始分', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="120" y="86" width="60" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(188, 98, 'A −1.5', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.15" x="260" y="86" width="240" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(508, 98, 'B −6.0', { mono: true, size: 9 }));
  body.push(cap(600, 98, '选 A（短）', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 129, '÷ 长度', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="120" y="118" width="30" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(158, 130, 'A −0.75', { mono: true, size: 9 }));
  body.push(`<rect class="sig-bar" style="--i:0.45" x="260" y="118" width="24" height="16" rx="3" fill="var(--seal)"/>`);
  body.push(cap(292, 130, 'B −0.6', { mono: true, size: 9 }));
  body.push(cap(600, 130, '选 B', { size: 9.5, weight: '650' }));
  body.push(cap(52, 158, 's(y) = Σlog p / |y|^α_len（式 9）：α_len=0 不归一、=1 完全按均分；条长 ∝ |分|', { mono: true, size: 9 }));

  body.push(cap(36, 198, 'KV 耦合：w 条 beam 共享公共前缀，整份复制则显存翻 w 倍', { size: 10.5, weight: '650' }));
  // 共享前缀块
  [0, 1, 2].forEach((i) => {
    body.push(gradCard(UID, 'warm', 52 + i * 62, 216, 54, 34, '#cbb98d', 8));
    body.push(cap(79 + i * 62, 237, `前缀块 ${i + 1}`, { size: 8.5, anchor: 'middle' }));
  });
  const pf = { id: 'pf', x: 52, y: 216, w: 178, h: 34, right: [230, 233], left: [52, 233], top: [141, 216], bottom: [141, 250] };
  nodes.push(pf);
  body.push(gradCard(UID, 'cool', 300, 210, 160, 40, '#aebcd2', 8));
  body.push(cap(380, 228, 'beam A', { size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(380, 243, '读共享块，不复制', { size: 8.5, anchor: 'middle' }));
  const ba = { id: 'ba', x: 300, y: 210, w: 160, h: 40, right: [460, 230], left: [300, 230], top: [380, 210], bottom: [380, 250] };
  nodes.push(ba);
  body.push(gradCard(UID, 'cool', 300, 264, 160, 40, '#aebcd2', 8));
  body.push(cap(380, 282, 'beam B', { size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(380, 297, '要写新 token', { size: 8.5, anchor: 'middle' }));
  const bb = { id: 'bb', x: 300, y: 264, w: 160, h: 40, right: [460, 284], left: [300, 284], top: [380, 264], bottom: [380, 304] };
  nodes.push(bb);
  body.push(gradCard(UID, 'seal', 520, 264, 120, 40, '#a83228', 8));
  body.push(cap(580, 282, '只复制该块', { size: 10.5, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(580, 297, '副本归 beam B', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  const cp = { id: 'cp', x: 520, y: 264, w: 120, h: 40, right: [640, 284], left: [520, 284], top: [580, 264], bottom: [580, 304] };
  nodes.push(cp);
  body.push(edge(pf, ba, { nodes, pulse: true, dur: 1.4, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(ba.left[0], ba.left[1], 1, 0));
  body.push(edge(pf, bb, { nodes, portTo: bb.left, pulse: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(bb.left[0], bb.left[1], 1, 0));
  body.push(edge(bb, cp, { nodes, pulse: true, dur: 1.2, delay: 0.9, dash: true, uid: UID, eid: 'c' }));
  body.push(arrowHead(cp.left[0], cp.left[1], 1, 0));
  body.push(cap(487, 258, '写时复制', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(52, 330, '公共前缀块只存一份；某条 beam 要在共享块内写新 token 时才复制该块（vLLM 论文 §4.4「copying one block of data」）', { size: 9.5 }));

  body.push(cap(36, 352, 'early stop：凑齐 w 条完整假设（遇 EOS）即停——再扩展只会让未完整候选的归一化分更难看', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 370, 'chat serving 以采样为主（多样性）；beam 多见于翻译/结构化抽取；投机解码保分布提速，目标不同（4.4）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 386, body, { label: 'beam 长度归一化前后两条候选分数条翻转选择；共享前缀块被 beam A 直读、beam B 写时只复制一块' }).svg();
}

/* ============================================================
 * 1.4 §5（afterHeading）— grammar → 自动机 → token mask 三步 + 三系统
 * ============================================================ */
function grammarMask() {
  const UID = 'i1s';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '结构化输出：约束编译成自动机，每步状态决定合法 token 集', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['warm', '#cbb98d', 36, '① 编译约束', 'regex / JSON schema / CFG → 自动机'],
    ['cool', '#aebcd2', 260, '② 每步查状态', '状态 s → 合法集 A(s)'],
    ['mid', '#c6c0af', 484, '③ mask + 采样', 'i ∉ A(s)：z_i = −∞，再采样'],
  ];
  steps.forEach(([g, stroke, x, t, sub], i) => {
    body.push(gradCard(UID, g, x, 44, 200, 64, stroke, 8));
    body.push(`<text class="dia-title" x="${x + 100}" y="70" text-anchor="middle" font-size="12">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 100}" y="90" text-anchor="middle" font-size="8.5">${sub}</text>`);
    nodes.push({ id: `s${i}`, x, y: 44, w: 200, h: 64, right: [x + 200, 76], left: [x, 76], top: [x + 100, 44], bottom: [x + 100, 108] });
  });
  body.push(edge('s0', 's1', { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(260, 76, 1, 0));
  body.push(edge('s1', 's2', { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(484, 76, 1, 0));

  // 状态机 mini 面板
  body.push(gradCard(UID, 'panel', 36, 128, 316, 136, '#cbb98d'));
  body.push(cap(52, 150, '逐步 mask 是合法性不变式（命题 5）', { size: 10.5, weight: '650' }));
  [[80, 's₀'], [170, 's₁'], [260, 's₂']].forEach(([x, t], i) => {
    body.push(`<circle cx="${x}" cy="196" r="15" fill="${i === 2 ? 'url(#' + UID + '-ok)' : 'var(--paper-raised)'}" stroke="${i === 2 ? '#a9bfa9' : '#c6c0af'}" stroke-width="1.4"/>`);
    if (i === 2) body.push(`<circle cx="${x}" cy="196" r="11" fill="none" stroke="#a9bfa9" stroke-width="1"/>`);
    body.push(cap(x, 200, t, { mono: true, size: 10, anchor: 'middle' }));
  });
  body.push(`<path class="dia-edge strong" d="M 95 196 H 155"/>`);
  body.push(arrowHead(155, 196, 1, 0));
  body.push(easePulse('M 95 196 H 155', 0.2, 1.4));
  body.push(`<path class="dia-edge strong" d="M 185 196 H 245"/>`);
  body.push(arrowHead(245, 196, 1, 0));
  body.push(easePulse('M 185 196 H 245', 0.8, 1.4));
  body.push(cap(125, 186, '∈ A(s₀)', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(215, 186, '∈ A(s₁)', { mono: true, size: 8, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 170 211 V 234"/>`);
  body.push(arrowHead(170, 234, 0, 1));
  body.push(cap(178, 230, '∉ A(s) → 死状态', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 254, '一步漏 mask → 后续怎么生成都无法被接受', { size: 9, color: 'var(--seal-deep)' }));

  // 三系统面板
  body.push(gradCard(UID, 'cool', 368, 128, 316, 136, '#aebcd2'));
  body.push(cap(384, 150, '三个系统：自动机类型 × mask 时机', { size: 10.5, weight: '650' }));
  body.push(cap(384, 172, 'Outlines：FSM · 离线建 index · 运行时 O(1) 查表', { size: 9 }));
  body.push(cap(384, 192, 'XGrammar：PDA · 无关 token 预计算 + 相关 token 查栈', { size: 9 }));
  body.push(cap(384, 212, 'guidance：状态化程序 · 运行时按程序状态施加', { size: 9 }));
  body.push(cap(384, 236, 'FSM 最便宜但只表正则；PDA 表嵌套递归；', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(384, 250, '程序最灵活、运行时逻辑最重', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkStrip(280, [
    '例：JSON schema 的嵌套递归是上下文无关而非正则 → 需要 PDA（XGrammar）',
    'Outlines 的 mask 开销与词表大小无关（预计算 index）；grammar 编译可异步化（9.4）',
  ], 42));
  body.push(sealCallout(334, ['答案不在 prompt 里，在采样前的 mask 里：逐步 mask 是输出合法性的充分保证']));
  body.push(cap(36, 378, '引擎集成归 5.4 / 6.1；本章只讲原理', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 392, body, { label: '结构化输出三步：编译约束、每步查状态、mask 采样；状态机合法转移与死状态，三系统自动机类型对照' }).svg();
}

/* ============================================================
 * 1.4 §6（afterHeading）— 浮点非结合 → reduction 漂移 → argmax 翻转
 * ============================================================ */
function batchInvariance() {
  const UID = 'i1t';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, 'greedy 也不可复现：浮点加法不结合，reduction 顺序随 batch 变', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 100, '#cbb98d'));
  body.push(cap(52, 66, '命题 6 反例（fp32 有效位 24 位）：a = 2²⁴、b = 1、c = −2²⁴', { mono: true, size: 10 }));
  body.push(cap(52, 90, '(a+b)+c：2²⁴+1 舍入回 2²⁴ → 2²⁴−2²⁴ = 0', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 110, 'a+(b+c)：1−2²⁴ = −16777215 可表 → 2²⁴−16777215 = 1', { mono: true, size: 10 }));
  body.push(cap(52, 132, '大数吃小数：对齐阶码时小数的有效位被移出窗口 —— 0 ≠ 1', { size: 9.5, weight: '650' }));

  const chain = [
    ['warm', '#cbb98d', 36, 150, 'batch 组成变', 'split-K 切分 / 归约树形状变'],
    ['mid', '#c6c0af', 206, 150, 'reduction 顺序变', '求和顺序随之不同'],
    ['cool', '#aebcd2', 376, 150, 'logits 末位漂移', '非结合律 → 比特不同'],
    ['bad', '#cf9d92', 546, 138, 'argmax 翻转', '两个 logit 接近时'],
  ];
  chain.forEach(([g, stroke, x, w, t, sub], i) => {
    body.push(gradCard(UID, g, x, 164, w, 56, stroke, 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="188" text-anchor="middle" font-size="11.5"${i === 3 ? ' fill="var(--seal-deep)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="206" text-anchor="middle" font-size="8.5">${sub}</text>`);
    nodes.push({ id: `b${i}`, x, y: 164, w, h: 56, right: [x + w, 192], left: [x, 192], top: [x + w / 2, 164], bottom: [x + w / 2, 220] });
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(`b${i}`, `b${i + 1}`, { nodes, pulse: true, dur: 1.2, delay: i * 0.35, uid: UID, eid: `e${i}` }));
    body.push(arrowHead(nodes[i + 1].left[0], nodes[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 242, '「concurrency + floating point」只是部分解释——batch 组成改变分区/顺序同样改结果，无需并发非确定性', { size: 9.5 }));

  body.push(gradCard(UID, 'ok', 36, 258, 316, 88, '#a9bfa9'));
  body.push(cap(52, 280, '解法：batch-invariant kernels', { size: 11, weight: '650' }));
  body.push(cap(52, 298, '固定 reduction order（RMSNorm/matmul/attention）', { size: 9 }));
  body.push(cap(52, 314, 'split-K 固定分区、禁 atomicAdd 非确定累加（3.4）', { size: 9 }));
  body.push(cap(52, 332, '代价：放弃最优并行度，吞吐下降——按需开关', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 368, 258, 316, 88, '#aebcd2'));
  body.push(cap(384, 280, '引擎模式入口（2026-11-23 核实）', { size: 10.5, weight: '650' }));
  body.push(cap(384, 298, 'vLLM：determinism/batch_invariant.py', { mono: true, size: 8.5 }));
  body.push(cap(384, 314, 'SGLang：srt/batch_invariant_ops/', { mono: true, size: 8.5 }));
  body.push(cap(384, 332, 'DeepInfer：DEEPINFER_BATCH_INVARIANT', { mono: true, size: 8.5 }));

  body.push(sealCallout(358, [
    '坑：「设了随机种子」≠「输出可复现」——种子只固定 Gumbel/categorical 随机数流，固定不了 logits 漂移',
    '要 bitwise 可复现须开 batch-invariant 模式且固定 batch 组成；只设种子不够',
  ], 42));

  return scene(720, 416, body, { label: 'fp32 非结合反例两种括号顺序得 0 与 1；batch 组成经 reduction 顺序漂移到 argmax 翻转四级链；batch-invariant 解法与引擎入口' }).svg();
}

/* ============================================================
 * 1.4 §7（afterHeading）— UTF-8 跨 chunk 缓冲 × 增量 KMP
 * ============================================================ */
function streamingDetok() {
  const UID = 'i1u';
  const body = [];
  const nodes = [];
  body.push(defsAll(UID));

  body.push(cap(36, 26, '流式 detokenization：token 边界与字符边界不对齐，状态要跨 chunk 携带', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 44, 648, 112, '#cbb98d'));
  body.push(cap(52, 66, 'UTF-8 跨 chunk：一个码点 1–4 字节，BPE 边界可能把多字节字符劈成两半', { size: 10 }));
  // 一个 3 字节字符被 token 边界劈开
  body.push(gradCard(UID, 'warm', 52, 80, 116, 36, '#cbb98d', 8));
  body.push(cap(110, 96, 'token 1', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(110, 110, 'E5 AD（前 2 字节）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(gradCard(UID, 'cool', 176, 80, 100, 36, '#aebcd2', 8));
  body.push(cap(226, 96, 'token 2', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(226, 110, '97（第 3 字节）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(`<line x1="172" y1="76" x2="172" y2="120" stroke="var(--seal)" stroke-width="1.2" stroke-dasharray="4 3"/>`);
  body.push(cap(172, 132, 'token 边界劈开字符', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  const t1 = { id: 't1', x: 52, y: 80, w: 116, h: 36, right: [168, 98], left: [52, 98], top: [110, 80], bottom: [110, 116] };
  const t2 = { id: 't2', x: 176, y: 80, w: 100, h: 36, right: [276, 98], left: [176, 98], top: [226, 80], bottom: [226, 116] };
  nodes.push(t1, t2);
  body.push(gradCard(UID, 'mid', 340, 80, 240, 36, '#c6c0af', 8));
  body.push(cap(460, 96, '待定字节缓冲', { size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(460, 110, '凑齐一个完整码点再 emit', { size: 8.5, anchor: 'middle' }));
  const buf = { id: 'buf', x: 340, y: 80, w: 240, h: 36, right: [580, 98], left: [340, 98], top: [460, 80], bottom: [460, 116] };
  nodes.push(buf);
  const over = 'M 110 80 V 72 H 460 V 80';
  body.push(`<path class="dia-edge" d="${over}"/>`);
  body.push(easePulse(over, 0, 1.6));
  body.push(arrowHead(460, 80, 0, 1));
  body.push(edge(t2, buf, { nodes, pulse: true, dur: 1.3, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(buf.left[0], buf.left[1], 1, 0));
  body.push(gradCard(UID, 'ok', 604, 80, 64, 36, '#a9bfa9', 8));
  body.push(cap(636, 102, '完整字', { size: 9.5, anchor: 'middle' }));
  const out = { id: 'out', x: 604, y: 80, w: 64, h: 36, right: [668, 98], left: [604, 98], top: [636, 80], bottom: [636, 116] };
  nodes.push(out);
  body.push(edge(buf, out, { nodes, pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 'c' }));
  body.push(arrowHead(out.left[0], out.left[1], 1, 0));
  body.push(cap(52, 148, '逐 token 独立解码会在半个字符处产出替换符（U+FFFD）或乱码——detokenizer 须跨 token 维护「待定字节」状态', { size: 9 }));

  body.push(cap(36, 180, 'stop 序列增量检测：朴素重扫 vs 增量 KMP', { size: 10.5, weight: '650' }));
  body.push(gradCard(UID, 'bad', 36, 192, 316, 84, '#cf9d92'));
  body.push(cap(52, 214, '朴素：每 chunk 重扫全段', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 234, '每 chunk O(n·m)，全程 O(n²·m)', { mono: true, size: 10 }));
  body.push(cap(52, 254, '长输出下平方级恶化', { size: 9 }));
  body.push(gradCard(UID, 'ok', 368, 192, 316, 84, '#a9bfa9'));
  body.push(cap(384, 214, '增量 KMP：状态跨 chunk 携带', { size: 10.5, weight: '650' }));
  body.push(cap(384, 234, '每字符 O(1) 摊还，全程 O(n)', { mono: true, size: 10 }));
  body.push(cap(384, 254, 'chunk 边界不重置——匹配进度是流式状态', { size: 9 }));

  body.push(gradCard(UID, 'panel', 36, 292, 648, 64, '#c6c0af'));
  body.push(cap(52, 314, 'DeepSeek Recipe（Rust）：多协议统一对话格式 · special-token 注入防护 · 分段并行 BPE · 流式状态机 + 增量 KMP', { size: 9.5 }));
  body.push(cap(52, 334, '注入防护是安全要件：用户输入含特殊 token 字面量须在 tokenize 阶段拦截，防伪造控制标记劫持生成', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 376, '实现详解归 7.4；本章只立原理与两个边界问题', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 390, body, { label: '三字节字符被 token 边界劈开，两片经待定字节缓冲凑齐再输出；朴素重扫 O(n²m) 与增量 KMP O(n) 对照，DeepSeek Recipe 工程落地' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/01-request-lifecycle-and-slos',
    replacesBlock: 0,
    title: '请求全链路：TTFT 段 × decode 段 × E2E 分解',
    svg: requestLifecycle,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/01-request-lifecycle-and-slos',
    afterHeading: /^## 2\. /,
    title: '延迟指标家族：时间轴上的 TTFT / TBT / TPOT 与均值陷阱',
    svg: latencyMetrics,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/01-request-lifecycle-and-slos',
    afterHeading: /^## 3\. /,
    title: '吞吐守恒 × goodput 定义：DistServe 2.1× 与在线 80% 披露',
    svg: goodputTriangle,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/01-request-lifecycle-and-slos',
    afterHeading: /^## 4\. /,
    title: '到达过程与 workload 形态：Poisson/burst × 两份数据 × 长度比',
    svg: workloadShapes,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/01-request-lifecycle-and-slos',
    afterHeading: /^## 5\. /,
    title: 'benchmark 五陷阱：concurrency ≠ batch 与最低声明集',
    svg: benchmarkTraps,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/02-prefill-decode-accounting',
    replacesBlock: 0,
    title: 'decode 每步 HBM 流量：权重共享一遍 × KV 逐序列全读',
    svg: decodeHbmTraffic,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/02-prefill-decode-accounting',
    replacesBlock: 1,
    title: 'Wide-EP：dispatch/combine 与每卡流量 ∝ 1/e',
    svg: wideEpDispatch,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/02-prefill-decode-accounting',
    afterHeading: /^## 2\. /,
    title: 'prefill FLOPs：参数项 + 二次项，满窗时 attention 占 70%',
    svg: prefillFlops,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/02-prefill-decode-accounting',
    afterHeading: /^## 4\. /,
    title: '临界 batch 存在条件：饱和强度对 ridge，T_c ≈ 393',
    svg: criticalBatch,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/02-prefill-decode-accounting',
    afterHeading: /^## 5\. /,
    title: 'MoE：流量两区间 × 每 expert batch Bk/E × 强度稀释 k/E',
    svg: moeExpertBatch,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/03-roofline-and-tradeoffs',
    replacesBlock: 0,
    title: 'roofline：decode 左斜线（饱和封顶）× prefill 右平台',
    svg: roofline,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/03-roofline-and-tradeoffs',
    afterHeading: /^## 4\. /,
    title: 'batch 三方权衡：X(B) 饱和 × TPOT(B) 仿射 × SLO 操作点',
    svg: batchTradeoff,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/03-roofline-and-tradeoffs',
    afterHeading: /^## 3\. /,
    title: 'Ascend 950 逐字披露 × scale-up domain：8 卡 → 72 卡 → 8192 卡',
    svg: ascendDomain,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/03-roofline-and-tradeoffs',
    afterHeading: /^## 5\. /,
    title: '排队延迟爆炸：1/(1−ρ) 极点 × Kingman 方差 × 余量规则',
    svg: queueExplosion,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/03-roofline-and-tradeoffs',
    afterHeading: /^## 6\. /,
    title: 'SLO 操作点：三约束夹出可行域，goodput 最优 ≠ 吞吐最优',
    svg: sloOperatingPoint,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    replacesBlock: 0,
    title: 'logits processor 链：顺序是语义的一部分',
    svg: processorChain,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    afterHeading: /^## 2\. /,
    title: 'top-p 核 = 累积首达阈的最小前缀 · 再归一化 · min-p 对照',
    svg: topPNucleus,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    afterHeading: /^## 4\. /,
    title: 'beam search：长度归一化翻转选择 × KV 写时复制',
    svg: beamCow,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    afterHeading: /^## 5\. /,
    title: '结构化输出：grammar → 自动机 → 每步 token mask',
    svg: grammarMask,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    afterHeading: /^## 6\. /,
    title: 'batch invariance：浮点非结合 → reduction 漂移 → argmax 翻转',
    svg: batchInvariance,
  },
  {
    dim: 'inference',
    slug: '01-principles-and-accounting/04-sampling-and-decoding',
    afterHeading: /^## 7\. /,
    title: '流式 detokenization：UTF-8 跨 chunk 缓冲 × 增量 KMP O(n)',
    svg: streamingDetok,
  },
];