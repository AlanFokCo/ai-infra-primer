// cluster P6（06-ai-gateway）场景图：签名插入（afterHeading 精确命中一行）
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs / cluster-p01.mjs
// （渐变卡 + feDropShadow 软阴影 + 左名/右指标双栏 + 暖→冷 ramp + 朱砂强调代价 + sig-bar 生长条 +
//   缓动 spline 脉冲 + 设计化 callout 取代密集文字 dump + 充足留白 + 三层字级）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入）；场景内渐变/阴影自带 defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 8。
// R2 升级：既有 12 图换获奖级视觉语言 + 为无图主要节补 8 图。
// census：P6 三章结构图均在 ```text 带语言围栏（6.1 §3 EPP 流 / 6.2 §1 两层 / §7 PD 两阶段 /
//   6.3 §3 两级排队）→ 管线逐字保留（非 census 块），签名图全走 afterHeading；yaml 教学配置带语言豁免。
// 签名插入：6.1 §1 落点不对称 / §2 InferencePool / §3 ext_proc / §4 Filter-Score-Pick / §5 决策延迟 / §6 命中放大；
//           6.2 §1 两层调度 / §2 策略目录 / §3 临界热份额 / §4 session 复用 / §5 fallback-retry / §6 多集群 /
//               §7 PD 两阶段 / §8 健康摘除；
//           6.3 §1 计量单位 / §2 token bucket / §3 两级排队 / §4 DRF / §5 优先级 / §6 成本归属。

import { scene, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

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

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// XML 转义（duo/chip 直插文本，含 < > & 的标签必须转义）
const esc = (s) => String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');

// 常用渐变组（暖→冷 ramp + 朱砂 + 面板）
const G = {
  warm: ['warm', '#f7edde', '#f0e1c8'], sand: ['sand', '#f4f0e3', '#ece4d0'],
  rose: ['rose', '#f8ebe6', '#f1d8cf'], cool: ['cool', '#eef1f4', '#e2e7ec'],
  deep: ['deep', '#e9edf2', '#d9e1ea'], ok: ['ok', '#ecf2ec', '#dfe9df'],
  seal: ['seal', '#c4503f', '#a83228'], panel: ['panel', '#fbf7ef', '#f4ecdd'],
};
const ST = { warm: '#cbb98d', sand: '#c6c0af', rose: '#cf9d92', cool: '#aebcd2', deep: '#9fb0c6', ok: '#a9bfa9', seal: '#a83228', panel: '#cbb98d' };
const defsAll = (UID) => gradDefs(UID, Object.values(G));

// 双栏卡：左名/副标、右指标/副注（热项朱砂）
const duo = (UID, g, x, y, w, h, name, sub, right, rsub, o = {}) => {
  const { mono = false, hot = false, nameSize = 13, subSize = 9.5, rightSize = 12 } = o;
  const t1 = y + h * 0.4, t2 = y + h * 0.74;
  const out = [gradCard(UID, g, x, y, w, h, ST[g] ?? '#c6c0af', o.rx ?? 10)];
  out.push(`<text class="dia-title${mono ? ' dia-mono' : ''}" x="${x + 16}" y="${t1}" font-size="${nameSize}">${esc(name)}</text>`);
  if (sub) out.push(`<text class="dia-sub${o.subMono ? ' dia-mono' : ''}" x="${x + 16}" y="${t2}" font-size="${subSize}">${esc(sub)}</text>`);
  if (right) out.push(`<text class="dia-mono" x="${x + w - 16}" y="${t1}" text-anchor="end" font-size="${rightSize}" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${esc(right)}</text>`);
  if (rsub) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${t2}" text-anchor="end" font-size="9">${esc(rsub)}</text>`);
  return out.join('');
};

// 设计化 callout（朱砂洗底，取代密集文字 dump）
const callout = (x, y, w, text, o = {}) => {
  const h = o.h ?? 26;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
    cap(x + 12, y + h / 2 + 3.5, text, { size: o.size ?? 9.5, color: 'var(--seal-deep)' });
};
// 中性结论条
const sumbar = (x, y, w, text, o = {}) => {
  const h = o.h ?? 26;
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
    cap(x + 12, y + h / 2 + 3.5, text, { size: o.size ?? 10, mono: o.mono ?? false, weight: '650' });
};
// 小芯片（圆角 + 居中文本）
const chip = (x, y, w, h, text, fill, stroke, o = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${o.rx ?? 6}" fill="${fill}" stroke="${stroke}" stroke-width="1"/>` +
  cap(x + w / 2, y + h / 2 + 3, text, { mono: o.mono ?? true, size: o.size ?? 8.5, anchor: 'middle', color: o.color ?? 'var(--ink)', weight: o.weight });
// 生长条 + 左标签 + 右值
const barRow = (label, x, y, w, fill, val, i, o = {}) =>
  cap(x - 10, y + 11, label, { mono: o.labelMono ?? false, size: 9, anchor: 'end', color: o.labelColor }) +
  `<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${Math.max(3, w)}" height="${o.h ?? 14}" rx="3" fill="${fill}"/>` +
  (val ? cap(x + Math.max(3, w) + 8, y + 11, val, { mono: true, size: 9.5, color: o.valColor ?? 'var(--ink-soft)', weight: o.weight }) : '');

/* ============================================================
 * 6.1 §1 — 落点不对称：同一条请求差 100 ms（新增）
 * ============================================================ */
function landingAsymmetry() {
  const UID = 'c6a';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '同一条请求，落点不同差 100 ms：Service 的轮转看不见前缀与队列', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'sand', 36, 92, 180, 56, '一条请求', '4096 token · 前缀 3072', '', '', { nameSize: 13, subSize: 9 }));
  b.push(duo(UID, 'ok', 300, 48, 384, 56, '落在持有前缀的实例', '3072 token 的 KV 已在本地', '省 98 ms', 'prefill 少算一段', { nameSize: 12.5, subSize: 9, rightSize: 12.5 }));
  b.push(duo(UID, 'rose', 300, 116, 384, 56, '落在冷实例', '前缀要从头算', '多花 98 ms', '同一条请求', { nameSize: 12.5, subSize: 9, rightSize: 12.5, hot: true }));
  b.push(duo(UID, 'warm', 300, 184, 384, 56, '落在积压 8192 token 的实例', '队列里还有别人的 prefill', '多等 248 ms', '排空上界（§5）', { nameSize: 12, subSize: 9, rightSize: 12.5, hot: true }));

  [['M 216 112 C 250 112, 264 76, 300 76', 0, 76], ['M 216 120 C 250 120, 264 144, 300 144', 0.4, 144], ['M 216 128 C 250 128, 264 212, 300 212', 0.8, 212]].forEach(([d, delay, y]) => {
    b.push(`<path class="dia-edge${delay === 0.4 ? ' strong' : ''}" d="${d}"/>`);
    b.push(easePulse(d, delay, 1.5));
    b.push(arrowHead(300, y, 1, 0));
  });

  b.push(`<rect class="dia-zone dia-zone-ink" x="36" y="254" width="648" height="84" rx="14"/>`);
  b.push(`<text class="dia-zone-label" x="52" y="276">Service 的轮转看不见这两件事</text>`);
  b.push(chip(52, 284, 196, 26, '前缀 KV 在哪台实例', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 9 }));
  b.push(chip(258, 284, 196, 26, '每台的队列有多深', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 9 }));
  b.push(chip(464, 284, 204, 26, 'GIE：转发前先问 EPP', 'var(--seal-wash)', 'var(--seal)', { mono: false, size: 9, color: 'var(--seal-deep)' }));
  b.push(cap(52, 328, 'HTTPRoute 的 backendRef 指向 InferencePool（不是 Service），EPP 回一个 podIP:port，网关照着转发', { size: 9 }));

  b.push(callout(36, 350, 648, '智能路由的收益来自不对称：局部性 + 负载。不对称为零时，决策开销白花（§5 边界反例）'));
  b.push(cap(36, 394, '本章设定：K8S v1.37 / GIE v1.6.2（InferencePool v1 GA）· 8 台 vLLM TP=1 单卡 H100 · Llama-3.1-8B', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 412, b, { label: '同一条 4096 token 请求三种落点：落在持有 3072 token 前缀 KV 的实例省 98 毫秒 prefill，落在冷实例多花 98 毫秒，落在积压 8192 token 的实例多等 248 毫秒；Service 轮转看不见前缀位置与队列深度，GIE 让 HTTPRoute backendRef 指向 InferencePool 并在转发前问 EPP；收益来自局部性与负载的不对称' }).svg();
}

/* ============================================================
 * 6.1 §2 — InferencePool：一等 backend（新增）
 * ============================================================ */
function inferencePool() {
  const UID = 'c6b';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'InferencePool：圈出一组模型实例，把「选哪个」交给 EPP', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'panel', 36, 48, 340, 236, ST.panel));
  b.push(cap(52, 70, 'CRD 字段（inferencepools.yaml@v1.6.2 核实）', { size: 9.5, color: 'var(--ink-faint)' }));
  const fields = [
    ['selector.matchLabels', '必填 · 同 namespace · 1–64 对'],
    ['targetPorts', '必填 · 1–8 个端口'],
    ['appProtocol', '默认 http（HTTP/1.1）'],
    ['endpointPickerRef', 'v1.5.0 起可选'],
    ['failureMode', '默认 FailClose'],
    ['status.parents', '≤32 个 Gateway'],
  ];
  fields.forEach(([k, v], i) => {
    const y = 92 + i * 26;
    b.push(cap(52, y, k, { mono: true, size: 9 }));
    b.push(cap(360, y, v, { size: 8.5, anchor: 'end', color: 'var(--ink-soft)' }));
    if (i < 5) b.push(`<line x1="52" y1="${y + 8}" x2="360" y2="${y + 8}" stroke="var(--rule-soft)" stroke-width="0.8"/>`);
  });
  b.push(cap(52, 262, '每个端口是一个独立 endpoint（podIP:port）', { size: 9, color: 'var(--seal-deep)' }));

  b.push(gradCard(UID, 'cool', 392, 48, 292, 236, ST.cool));
  b.push(cap(408, 70, 'selector 圈出的 8 台 pod（同 namespace）', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let i = 0; i < 8; i++) {
    const x = 408 + (i % 2) * 136, y = 82 + Math.floor(i / 2) * 32;
    b.push(chip(x, y, 124, 26, `pod ${i + 1} · :8000`, 'var(--paper-raised)', '#aebcd2', { size: 8.5 }));
  }
  b.push(`<path class="dia-edge strong" d="M 376 159 H 404"/>`);
  b.push(easePulse('M 376 159 H 404', 0.4, 1.2));
  b.push(arrowHead(404, 159, 1, 0));
  b.push(`<rect class="sig-cell" style="--i:0.9" x="406" y="144" width="128" height="30" rx="8" fill="none" stroke="var(--seal)" stroke-width="1.4"/>`);
  b.push(cap(408, 220, '朱砂圈 = EPP 为这条请求选中的 endpoint', { size: 8, color: 'var(--seal-deep)' }));
  b.push(cap(408, 236, 'wide-EP：每个 DP rank 一个端口 8000–8007', { size: 8.5 }));
  b.push(cap(408, 254, '8 端口恰在 maxItems 8 之内，router 选到 rank', { size: 8.5 }));
  b.push(cap(408, 272, 'EPP 从这 8 个 podIP:8000 里挑一个', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(cap(36, 308, '两个边界反例', { size: 10.5, weight: '650' }));
  b.push(chip(36, 318, 316, 30, '跨 namespace 的同标签 pod 不被选中', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 9 }));
  b.push(chip(368, 318, 316, 30, 'targetPorts 列 9 个端口 → CRD 校验拒绝', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 9 }));
  b.push(callout(36, 360, 648, 'InferenceModel 已移除（v1.6.2 无此 CRD）→ 模型级 priority/criticality 由 llm-d InferenceObjective 承接'));
  b.push(cap(36, 404, 'InferencePool 替代的是「Gateway backend」角色，不替代 Service 的集群内发现；pod 仍可由 Service 暴露作其他用途', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 420, b, { label: 'InferencePool CRD 字段：selector 必填同 namespace 1 到 64 对标签，targetPorts 必填 1 到 8 个端口且每端口是独立 endpoint，appProtocol 默认 http，endpointPickerRef 自 v1.5.0 可选，failureMode 默认 FailClose，status.parents 最多 32；selector 圈出同 namespace 8 台 pod 的 podIP 8000，wide-EP 每 DP rank 一个端口 8000 到 8007；反例跨 namespace 不选与 9 端口被拒；InferenceModel 移除由 llm-d InferenceObjective 承接' }).svg();
}

/* ============================================================
 * 6.1 §3 — EPP ext_proc 外挂决策点（升级）
 * ============================================================ */
function eppExtProc() {
  const UID = 'c6c';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '网关怎么问 EPP：ext_proc gRPC 双向流，不改代理自身的路由代码', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'sand', 36, 96, 120, 52, 'Client', 'HTTP 请求', '', '', { nameSize: 12.5, subSize: 8.5 }));
  b.push(duo(UID, 'cool', 210, 96, 190, 52, 'Gateway', 'Envoy / Istio / agentgateway', '', '', { nameSize: 12.5, subSize: 8 }));
  b.push(duo(UID, 'rose', 470, 52, 214, 64, 'EPP（端点选择器）', 'Filter → Score → Pick', '', '', { nameSize: 12, subSize: 9 }));
  b.push(duo(UID, 'ok', 470, 214, 214, 56, 'vLLM pod（选中实例）', 'podIP:port', '', '', { nameSize: 11.5, subSize: 9, subMono: true }));

  b.push(`<path class="dia-edge strong" d="M 156 122 H 210"/>`);
  b.push(easePulse('M 156 122 H 210', 0, 1.2));
  b.push(arrowHead(210, 122, 1, 0));
  b.push(cap(183, 112, 'HTTP', { mono: true, size: 8, anchor: 'middle' }));

  const up = 'M 310 100 C 370 78, 410 78, 470 84';
  b.push(`<path class="dia-edge" d="${up}"/>`);
  b.push(easePulse(up, 0.3, 1.5));
  b.push(arrowHead(470, 84, 1, 0.1));
  b.push(cap(390, 56, 'ext_proc gRPC 双向流', { size: 9, anchor: 'middle', color: 'var(--ink-soft)' }));
  b.push(cap(390, 70, '请求 headers/body（+subset）', { size: 8, anchor: 'middle' }));

  const down = 'M 470 110 C 430 132, 430 140, 400 140';
  b.push(`<path class="dia-edge" d="${down}"/>`);
  b.push(easePulse(down, 0.9, 1.5));
  b.push(arrowHead(400, 140, -1, 0));
  b.push(cap(404, 160, 'x-gateway-destination-endpoint', { mono: true, size: 8 }));
  b.push(cap(404, 174, 'header 与 metadata 须一致，否则 503/429', { size: 8, color: 'var(--seal-deep)' }));

  const fwd = 'M 310 148 C 360 200, 410 242, 470 242';
  b.push(`<path class="dia-edge strong" d="${fwd}"/>`);
  b.push(easePulse(fwd, 1.3, 1.4));
  b.push(arrowHead(470, 242, 1, 0));
  b.push(cap(380, 262, '转发 podIP:port', { size: 9, anchor: 'middle' }));

  b.push(`<path class="dia-edge dash" d="M 577 214 V 116"/>`);
  b.push(easePulse('M 577 214 V 116', 1.7, 1.6));
  b.push(arrowHead(577, 116, 0, -1));
  b.push(cap(590, 150, 'metrics 拉取', { size: 8.5 }));
  b.push(cap(590, 164, 'KV 占用 / 队列 /', { size: 8 }));
  b.push(cap(590, 178, '前缀事件', { size: 8 }));

  b.push(cap(36, 182, 'HTTPRoute backendRef', { size: 9 }));
  b.push(cap(36, 196, '= InferencePool（不是 Service）', { size: 9 }));

  b.push(gradCard(UID, 'panel', 36, 282, 648, 86, ST.panel));
  b.push(cap(52, 302, '协议三条（implementers 页逐字）', { size: 9.5, color: 'var(--ink-faint)' }));
  [['subset', '可选候选子集，EPP 必须从中选；列表空或无合格 endpoint → 503'],
   ['destination', '选中 endpoint；header 与 dynamic_metadata 必须一致，否则 503/429'],
   ['fallback', '可选单个重试备选（6.2 §5）']].forEach(([k, v], i) => {
    const y = 322 + i * 18;
    b.push(cap(52, y, k, { mono: true, size: 9, color: 'var(--seal-deep)' }));
    b.push(cap(140, y, v, { size: 9 }));
  });

  b.push(callout(36, 380, 648, 'lwepp 只是 round-robin 参考实现（服务 conformance 测试）；生产 prefix/KV/queue scoring 在 llm-d-router'));
  b.push(cap(36, 422, 'body mode 仅 FULL_DUPLEX_STREAMED（流式 body 是前缀解析前提）；共享所有权：多 controller 可同管一池，不得独占', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 440, b, { label: 'EPP 经 Envoy ext_proc gRPC 双向流外挂决策：Client HTTP 到 Gateway，HTTPRoute backendRef 指向 InferencePool，网关把请求 headers body 发 EPP，EPP 经 Filter Score Pick 返回 x-gateway-destination-endpoint，header 与 dynamic_metadata 须一致否则 503 429，网关转发 podIP port 到选中 vLLM pod，EPP 拉取 pod 的 KV 占用队列前缀事件；协议 subset 空 503、destination 须一致、fallback 单备选；lwepp 仅 round-robin 参考，生产 scoring 在 llm-d-router' }).svg();
}

/* ============================================================
 * 6.1 §4 — Filter→Score→Pick + scoring 反转（升级）
 * ============================================================ */
function filterScorePick() {
  const UID = 'c6d';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'Filter → Score → Pick：先剔不合格，再打分，最后选一个', { size: 12.5, color: 'var(--ink-soft)' }));

  const stages = [
    ['rose', 36, 'Filter（硬约束）', '负载超 gate、PD 角色不符 → 剔除'],
    ['cool', 260, 'Score（软偏好）', '各维打 0–1 分，加权求和'],
    ['ok', 484, 'Pick（选择）', 'max-score 默认 / 加权随机'],
  ];
  stages.forEach(([g, x, name, sub], i) => {
    b.push(duo(UID, g, x, 48, 200, 64, name, sub, '', '', { nameSize: 12, subSize: 8.5 }));
    if (i < 2) {
      const d = `M ${x + 200} 80 H ${x + 224}`;
      b.push(`<path class="dia-edge strong" d="${d}"/>`);
      b.push(easePulse(d, i * 0.4, 1.0));
      b.push(arrowHead(x + 224, 80, 1, 0));
    }
  });
  b.push(cap(36, 132, 'ProfileHandler 编排多 profile；scorer 覆盖 prefix / kv / queue / latency / lora / session / token-load', { size: 8.5, color: 'var(--ink-faint)' }));

  // 场景一：A 0.505 胜 B 0.410（条段宽 = 贡献 × 300）
  b.push(gradCard(UID, 'panel', 36, 150, 316, 162, ST.panel));
  b.push(cap(52, 170, '场景一：A 缓存热但重载，B 缓存冷但轻载', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(cap(52, 192, '实例 A', { size: 9.5, weight: '650' }));
  b.push(`<rect class="sig-bar" style="--i:0" x="52" y="198" width="112.5" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.2" x="167.5" y="198" width="9" height="16" rx="3" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.4" x="179.5" y="198" width="30" height="16" rx="3" fill="#c9c4b8"/>`);
  b.push(cap(218, 211, '0.505', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(52, 230, '前缀 0.75 · KV 占用 0.9 · 队列 8', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(52, 252, '实例 B', { size: 9.5, weight: '650' }));
  b.push(`<rect class="sig-bar" style="--i:0.6" x="52" y="258" width="63" height="16" rx="3" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.8" x="118" y="258" width="60" height="16" rx="3" fill="#c9c4b8"/>`);
  b.push(cap(186, 271, '0.410', { mono: true, size: 10.5 }));
  b.push(cap(52, 290, '前缀 0 · KV 占用 0.3 · 队列 0', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(52, 306, 'A 胜：命中偏好压过负载差', { size: 9, color: 'var(--seal-deep)' }));

  // 场景二：A 负载升 → 0.390 < 0.410，B 胜
  b.push(gradCard(UID, 'rose', 368, 150, 316, 162, ST.rose));
  b.push(cap(384, 170, '场景二：A 负载升到 KV 0.95 · 队列 16', { size: 9.5, color: 'var(--seal-deep)' }));
  b.push(cap(384, 192, '实例 A（过载）', { size: 9.5, weight: '650' }));
  b.push(`<rect class="sig-bar" style="--i:1.0" x="384" y="198" width="112.5" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  b.push(`<rect class="sig-bar" style="--i:1.2" x="499.5" y="198" width="4.5" height="16" rx="2" fill="#cbb98d"/>`);
  b.push(cap(512, 211, '0.390', { mono: true, size: 10.5 }));
  b.push(cap(384, 230, '前缀 0.75 · KV 占用 0.95 · 队列 16', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(384, 252, '实例 B（不变）', { size: 9.5, weight: '650' }));
  b.push(`<rect class="sig-bar" style="--i:1.4" x="384" y="258" width="63" height="16" rx="3" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:1.6" x="450" y="258" width="60" height="16" rx="3" fill="#c9c4b8"/>`);
  b.push(cap(518, 271, '0.410', { mono: true, size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  b.push(cap(384, 290, '前缀 0 · KV 占用 0.3 · 队列 0', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(384, 306, 'B 胜：负载项压倒亲和', { size: 9, color: 'var(--seal-deep)' }));

  b.push(cap(36, 332, '条段 = 前缀（朱砂）/ KV 余量（赭）/ 队列余量（灰）；教学权重 0.5 / 0.3 / 0.2，score 越高越好', { size: 9 }));

  b.push(gradCard(UID, 'sand', 36, 344, 316, 76, ST.sand));
  b.push(cap(52, 366, 'approx：本地滚动 hash + LRU', { size: 10.5, weight: '650' }));
  b.push(cap(52, 384, '字符近似 token · 64-token block · 无外部依赖', { size: 8.5 }));
  b.push(cap(52, 402, '盲区：不知道引擎已经驱逐', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(gradCard(UID, 'cool', 368, 344, 316, 76, ST.cool));
  b.push(cap(384, 366, 'precise：真 token + 全局索引', { size: 10.5, weight: '650' }));
  b.push(cap(384, 384, 'tokenizer 服务 + KVEvents（ZMQ）→ Indexer', { size: 8.5 }));
  b.push(cap(384, 402, '感知驱逐；索引含 HBM/DRAM/NVMe/shared 四层', { size: 8.5 }));

  b.push(callout(36, 432, 648, '亲和是软偏好，不是硬绑定：Filter 的 TTFT load gate 直接剔除过载热实例，不必等 Score 反转'));
  b.push(cap(36, 474, 'Latency Predictor（xgboost sidecar）预测每候选 TTFT/TPOT：router pod 18 vCPU / 24 GiB —— 决策层不是免费的', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 490, b, { label: 'Filter Score Pick 三段流水线：Filter 硬约束剔除负载超 gate 与 PD 角色不符候选，Score 软偏好各维 0 到 1 打分加权求和，Pick 选 max-score 默认或加权随机；教学权重 0.5 0.3 0.2 下实例 A 缓存热重载得 0.505 胜 B 0.410，A 负载升到 KV 0.95 队列 16 得 0.390 则 B 胜，亲和是可被负载压倒的软偏好；前缀索引 approx 本地滚动 hash LRU 对 precise 真 token 全局 Indexer 感知驱逐' }).svg();
}

/* ============================================================
 * 6.1 §5 — 决策开销值多少命中：T_be ≈ 66 token（升级）
 * ============================================================ */
function decisionLatency() {
  const UID = 'c6e';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '2 ms 的决策开销，值多少 token 的命中？', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'sand', 36, 48, 150, 48, ST.sand, 8));
  b.push(cap(111, 68, 't_hop = 1 ms', { mono: true, size: 10.5, anchor: 'middle' }));
  b.push(cap(111, 84, '网关↔EPP 往返', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'cool', 216, 48, 210, 48, ST.cool, 8));
  b.push(cap(321, 68, '解析 + 索引 + 打分 = 1 ms', { size: 10, anchor: 'middle' }));
  b.push(cap(321, 84, '8 候选 · 滚动 hash + LRU', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'seal', 456, 48, 150, 48, ST.seal, 8));
  b.push(cap(531, 68, 't_epp = 2 ms', { mono: true, size: 11, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  b.push(cap(531, 84, '教学假设，非实测', { size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  [['M 186 72 H 216', 0], ['M 426 72 H 456', 0.4]].forEach(([d, delay]) => {
    b.push(`<path class="dia-edge strong" d="${d}"/>`);
    b.push(easePulse(d, delay, 1.0));
  });
  b.push(cap(201, 66, '+', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(cap(441, 66, '=', { size: 11, anchor: 'middle', color: 'var(--ink-faint)' }));
  b.push(cap(620, 68, 'precise + 跨 AZ', { size: 8 }));
  b.push(cap(620, 82, '→ 5 ms', { mono: true, size: 8 }));

  b.push(sumbar(36, 110, 648, 'T_be = t_epp × C_P = 0.002 × 32983 ≈ 66 token（C_P = 32,983 token/s）', { mono: true, size: 10.5 }));

  // 命中长度数轴 0..3200 → x120..660
  b.push(`<line class="dia-edge strong" x1="120" y1="170" x2="660" y2="170"/>`);
  b.push(`<rect class="dia-mx-hot" x="126" y="163" width="11" height="14" rx="2"/>`);
  b.push(cap(131, 156, 'T_be ≈ 66', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(400, 156, '命中超过 T_be，净收益为正', { size: 9, anchor: 'middle' }));
  b.push(cap(638, 156, '本章命中 3072', { size: 8.5, anchor: 'middle' }));
  b.push(`<line class="dia-edge" x1="638" y1="164" x2="638" y2="176"/>`);
  b.push(cap(120, 190, '0', { mono: true, size: 7.5, anchor: 'middle' }));
  b.push(cap(638, 190, '= 46.6× T_be', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(330, 190, '5 ms → T_be ≈ 165，仍远小于多轮历史', { size: 8, anchor: 'middle' }));
  b.push(easePulse('M 120 170 H 660', 0.6, 2.4));

  b.push(cap(36, 222, '两个收益（本章请求 4096 token，命中 3072）', { size: 10.5, weight: '650' }));
  b.push(barRow('命中节省', 160, 232, 98.14 * 1.8, `url(#${UID}-seal)`, '98.14 ms', 0, { weight: '650', valColor: 'var(--seal-deep)' }));
  b.push(barRow('队列避免', 160, 262, 248.4 * 1.8, `url(#${UID}-warm)`, '248.4 ms', 0.3));
  b.push(cap(160, 292, '队列避免 = 8192 / 32983 ≈ 248.4 ms，是 t_epp 的 124 倍（上界；chunked prefill 可更低）', { size: 8.5 }));
  b.push(cap(160, 312, '减 t_epp 2 ms → 净收益恒正（命中放大 85.87 + 队列 0–248 − 2）', { size: 9, color: 'var(--seal-deep)' }));

  b.push(callout(36, 326, 648, '边界反例：命中不足 66 token 且各实例负载一样 → 省不回决策开销，2 ms 纯亏'));
  b.push(cap(36, 368, '全量 prefill 65.84 TFLOP ≈ 133.07 ms，命中省 73.75%（inference 2.2 §4 同比例；该章按理想算力折 49 ms）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 386, '短上下文极限：节省 ≈ 线性项 T_hit/C_P；attention 项非负，所以式 (2) 是保守上界（实际 break-even 更低）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, b, { label: '决策开销分解 t_hop 1 毫秒加解析索引打分 1 毫秒等于 t_epp 2 毫秒教学假设；break-even 命中长度 T_be 等于 t_epp 乘 C_P 等于 0.002 乘 32983 约 66 token，数轴上本章命中 3072 是 46.6 倍，precise 加跨 AZ 5 毫秒对应 165 token；命中节省 98.14 毫秒条对队列避免 248.4 毫秒条等于 t_epp 的 124 倍；边界反例命中不足 66 且负载同质净收益非正' }).svg();
}

/* ============================================================
 * 6.1 §6 — 网关级命中放大：85.87 ms（升级）
 * ============================================================ */
function hitAmplification() {
  const UID = 'c6f';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '网关级命中放大：把请求送到持有前缀的那台实例', { size: 12.5, color: 'var(--ink-soft)' }));

  for (let i = 0; i < 8; i++) {
    const x = 36 + i * 82, hot = i === 0;
    b.push(gradCard(UID, hot ? 'rose' : 'sand', x, 48, 72, 40, hot ? ST.rose : ST.sand, 6));
    b.push(cap(x + 36, 64, `实例 ${i}`, { size: 8.5, anchor: 'middle' }));
    b.push(cap(x + 36, 78, hot ? '持有前缀' : '冷', { size: 7.5, anchor: 'middle', color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  }
  b.push(cap(36, 108, 'k = 1 台持有目标前缀（首条请求算出并缓存）· 池内 8 台 · 单请求命中省 98.14 ms', { size: 9 }));

  b.push(barRow('轮转放置', 160, 122, 12.27 * 4, '#c9c4b8', '12.27 ms', 0));
  b.push(barRow('亲和路由', 160, 152, 98.14 * 4, `url(#${UID}-seal)`, '98.14 ms', 0.3, { weight: '650', valColor: 'var(--seal-deep)' }));
  b.push(cap(160, 182, '落点概率 1/8', { size: 8, color: 'var(--ink-faint)' }));
  b.push(cap(400, 182, '落点概率 ≈ 1（驱逐与 load gate 除外）', { size: 8, color: 'var(--ink-faint)' }));
  b.push(`<path class="dia-edge strong" d="M 209 190 V 198 H 552 V 190" stroke="var(--seal)"/>`);
  b.push(cap(380, 214, '增量 85.87 ms · 减 2 ms 决策开销 → 净 83.87 ms', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  b.push(duo(UID, 'rose', 36, 228, 316, 52, '毛增量 ÷ 开销', '85.87 / 2', '≈ 42.9×', '净收益 ÷ 开销 ≈ 41.9（83.87 / 2）', { mono: true, hot: true, nameSize: 11, rightSize: 12.5 }));
  b.push(duo(UID, 'cool', 368, 228, 316, 52, 'k = 8（全部持有）', '共享存储 / 广播预热', '增量 = 0', '路由退化为纯负载均衡', { nameSize: 11, rightSize: 12 }));

  b.push(gradCard(UID, 'panel', 36, 296, 648, 92, ST.panel));
  b.push(cap(52, 316, '生产披露（厂商自报，测量条件与教学算例不同，不混算）', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(chip(52, 326, 196, 28, 'GKE：TTFT −35%+ · 命中 35%→70%', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 8 }));
  b.push(chip(258, 326, 196, 28, 'IBM：~98% 命中 · ~$0.11/M', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 8 }));
  b.push(chip(464, 326, 204, 28, 'TPU：TTFT −85%+ · 吞吐 2.4×', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 8 }));
  b.push(cap(52, 374, '命中率翻倍与式 (4)「落点概率提升 → 期望节省提升」方向一致；幅度取决于 workload 局部性与实例数', { size: 8.5 }));

  b.push(callout(36, 400, 648, '亲和不是命中保证：字符≈token 偏差、引擎驱逐、本地索引滞后都会让落点≠命中；SLO 预算要留 miss 余量'));
  b.push(cap(36, 442, '只计线性项时增量 81.50 ms，结论不变；跨机取 KV 的带宽计算见 inference 2.4/8.3', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 458, b, { label: '网关级命中放大：8 台实例只有实例 0 持有目标前缀，轮转放置落点概率八分之一期望节省 12.27 毫秒，亲和路由落点概率约 1 期望 98.14 毫秒，增量 85.87 毫秒减 2 毫秒决策开销净 83.87；毛增量比开销 42.9 倍净比 41.9；k 等于 8 全部持有时增量为零路由退化纯负载均衡；生产披露 GKE TTFT 降 35% 命中率 35 到 70、IBM 约 98% 命中、TPU TTFT 降 85% 吞吐 2.4 倍为厂商自报；亲和不是命中保证' }).svg();
}

/* ============================================================
 * 6.2 §1 — 两层调度：网关选实例 / 引擎选 iteration（升级）
 * ============================================================ */
function twoLayerScheduling() {
  const UID = 'c6g';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '两层调度：网关选实例（每请求一次），引擎选 iteration（连续组批）', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'cool', 36, 48, 316, 180, ST.cool));
  b.push(cap(52, 70, '网关层（本章）', { size: 10.5, weight: '650' }));
  b.push(duo(UID, 'deep', 52, 80, 284, 44, '请求到达 → 路由策略选实例', '一次性决策 · 失败可 retry', '', '', { nameSize: 10.5, subSize: 8 }));
  [['信号', 'prefix index / KV 占用 / 队列 / 会话 id'], ['决策频率', '每请求一次（+retry）'], ['可见范围', '跨实例 metrics 快照（有滞后）']].forEach(([k, v], i) => {
    const y = 146 + i * 20;
    b.push(cap(52, y, k, { size: 9, weight: '650' }));
    b.push(cap(112, y, v, { size: 8.5 }));
  });
  b.push(cap(52, 212, '多副本同读「X 最闲」快照 → 一起涌向 X（herd）', { size: 8, color: 'var(--seal-deep)' }));

  b.push(gradCard(UID, 'warm', 368, 48, 316, 180, ST.warm));
  b.push(cap(384, 70, '引擎层（inference 4.1/4.2/4.3）', { size: 10.5, weight: '650' }));
  b.push(duo(UID, 'sand', 384, 80, 284, 44, 'waiting queue → 每 iteration 组 batch', '连续决策 · 可抢占可重排', '', '', { nameSize: 9.5, subSize: 8 }));
  [['信号', '本地块表 / 前缀树 / running batch'], ['决策频率', '每 iteration（continuous batching）'], ['可见范围', '本实例完整状态']].forEach(([k, v], i) => {
    const y = 146 + i * 20;
    b.push(cap(384, y, k, { size: 9, weight: '650' }));
    b.push(cap(444, y, v, { size: 8.5 }));
  });
  b.push(cap(384, 212, '引擎内调度的数学归这些章，本章不重推', { size: 8, color: 'var(--ink-faint)' }));

  b.push(`<path class="dia-edge strong" d="M 336 102 H 384"/>`);
  b.push(easePulse('M 336 102 H 384', 0, 1.2));
  b.push(arrowHead(384, 102, 1, 0));
  b.push(cap(360, 94, '选中实例', { size: 7.5, anchor: 'middle' }));
  const ret = 'M 526 228 V 252 H 194 V 228';
  b.push(`<path class="dia-edge dash" d="${ret}"/>`);
  b.push(easePulse(ret, 0.6, 1.8));
  b.push(arrowHead(194, 228, 0, -1));
  b.push(cap(360, 268, '引擎 metrics（等待请求数 / KV 占用 / 前缀事件）回传网关 = 第一层信号源', { size: 8.5, anchor: 'middle' }));

  b.push(cap(36, 296, '两层的 cache-aware 不重复：引擎排「本实例等待队列谁先跑」，网关排「这条请求去哪台实例」', { size: 9.5 }));
  b.push(cap(36, 314, 'least-request 是引擎等待队列长度的跨实例代理信号——网关看到的是快照，不是 iteration 级实时状态', { size: 9.5 }));
  b.push(chip(36, 326, 200, 26, 'top-k：最闲 k 台里随机选', 'var(--paper-raised)', '#a9bfa9', { mono: false, size: 8.5 }));
  b.push(chip(246, 326, 200, 26, 'power-of-two：抽两台选轻的', 'var(--paper-raised)', '#a9bfa9', { mono: false, size: 8.5 }));
  b.push(chip(456, 326, 228, 26, 'weighted-random：按分数加权抽', 'var(--paper-raised)', '#a9bfa9', { mono: false, size: 8.5 }));
  b.push(callout(36, 364, 648, '随机化是信号滞后下 herd 的标准解药：三个平台各配一处，名字不同、原理相同'));

  return scene(720, 404, b, { label: '两层调度：网关层请求到达路由策略选实例，每请求一次决策失败可 retry，信号是跨实例 prefix index KV 占用队列会话 id 快照有滞后；引擎层 waiting queue 每 iteration 组 batch 连续决策可抢占可重排，信号是本实例完整状态；选中实例从网关到引擎，引擎 metrics 回传网关作第一层信号源；多副本同读最闲快照造成 herd，top-k power-of-two weighted-random 三种随机化是解药' }).svg();
}

/* ============================================================
 * 6.2 §2 — 策略目录：按信号分五类 + herd 解药（新增）
 * ============================================================ */
function strategyCatalog() {
  const UID = 'c6h';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '策略目录按信号分类：名字随平台漂移，信号不变', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'panel', 36, 44, 648, 204, ST.panel));
  b.push(cap(52, 64, '信号类', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(cap(150, 64, '看什么信号', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(cap(380, 64, '三平台的名字（已核实）', { size: 8.5, color: 'var(--ink-faint)' }));
  const rows = [
    ['无信号', '轮转 / 均匀', 'roundrobin · random · random-picker'],
    ['负载', '活跃请求数 / 队列 / token 积压', 'least-request 家族 · queue-scorer'],
    ['局部性', '前缀匹配长度', 'prefixaware · prefix-cache-scorer'],
    ['KV 位置', 'KV 在哪 / 占用率', 'kvaware · least-kv-cache'],
    ['会话', '会话标识', 'session · session-affinity（Redis）'],
    ['SLO（扩展）', '预测 TTFT/TPOT', 'slo · latency-scorer'],
    ['PD（§7）', 'role + 两阶段决策', 'disaggregated_prefill · pd'],
  ];
  rows.forEach(([k, sig, names], i) => {
    const y = 84 + i * 24;
    b.push(cap(52, y, k, { size: 9, weight: '650' }));
    b.push(cap(150, y, sig, { size: 8.5 }));
    b.push(cap(380, y, names, { mono: true, size: 8 }));
    if (i < 6) b.push(`<line x1="52" y1="${y + 7}" x2="668" y2="${y + 7}" stroke="var(--rule-soft)" stroke-width="0.8"/>`);
  });

  b.push(gradCard(UID, 'rose', 36, 262, 316, 110, ST.rose));
  b.push(cap(52, 282, 'herd：多副本同读一份快照', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  [52, 142, 232].forEach((x, i) => {
    b.push(chip(x, 292, 80, 22, `副本 ${i + 1}`, 'var(--paper-raised)', '#cf9d92', { mono: false, size: 8.5 }));
    b.push(`<path class="dia-edge" d="M ${x + 40} 314 C ${x + 40} 322, 184 320, 184 330"/>`);
  });
  b.push(easePulse('M 92 314 C 92 322, 184 320, 184 330', 0.2, 1.4));
  b.push(arrowHead(184, 330, 0, 1));
  b.push(chip(52, 332, 264, 26, '实例 X：瞬间从最闲变最忙', 'var(--seal-wash)', 'var(--seal)', { mono: false, size: 9, color: 'var(--seal-deep)' }));

  b.push(gradCard(UID, 'ok', 368, 262, 316, 110, ST.ok));
  b.push(cap(384, 282, '解药：把「选最闲」改成随机化', { size: 10, weight: '650' }));
  b.push(cap(384, 306, 'AIBrix least-request-top-k：最闲 k 台里随机选', { size: 8.5 }));
  b.push(cap(384, 326, 'llm-d weighted-random-picker：按分数加权抽', { size: 8.5 }));
  b.push(cap(384, 346, 'power-of-two：抽两台选较轻者，不保证全局最小', { size: 8.5 }));

  b.push(callout(36, 384, 648, '选型先问「我有什么信号、信号多新」，再问「叫什么」——信号是快照，就有滞后与 herd'));
  b.push(cap(36, 426, '入口三平台各异：production-stack helm routingLogic enum · AIBrix header/env/annotation 三级 · llm-d EndpointPickerConfig', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 442, b, { label: '路由策略目录按信号分七行：无信号轮转、负载看活跃请求数队列 token 积压、局部性看前缀匹配长度、KV 位置看占用率、会话看标识、SLO 看预测 TTFT TPOT、PD 看 role 两阶段；三平台名字不同信号相同；herd 面板三个网关副本同读最闲快照一起涌向实例 X 使其瞬间变最忙，解药是 top-k weighted-random power-of-two 随机化' }).svg();
}

/* ============================================================
 * 6.2 §3 — 临界热份额 f*=0.175 + 三策略权衡（升级）
 * ============================================================ */
function criticalHotShare() {
  const UID = 'c6i';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '临界热份额：热请求占多少时，纯亲和必然过载', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：ρ_hot = 4f（f 0..1 → x120..400；ρ 0..3.5 → y240..60）
  b.push(cap(36, 52, '热实例利用率 ρ_hot = f × λ/μ_inst（式 1，对 f 线性）', { mono: true, size: 9 }));
  b.push(`<line class="dia-edge strong" x1="120" y1="240" x2="400" y2="240"/>`);
  b.push(`<line class="dia-edge" x1="120" y1="240" x2="120" y2="60"/>`);
  b.push(`<path class="dia-edge strong" d="M120 240 L365 60"/>`);
  b.push(easePulse('M120 240 L365 60', 0.4, 2.2));
  b.push(`<line class="dia-edge dash" x1="120" y1="204" x2="400" y2="204" stroke="var(--seal)"/>`);
  b.push(cap(398, 216, 'gate = 0.7', { mono: true, size: 7.5, anchor: 'end', color: 'var(--seal-deep)' }));
  b.push(`<line class="dia-edge dash" x1="169" y1="204" x2="169" y2="240" stroke="var(--seal)"/>`);
  b.push(cap(169, 254, 'f* = 0.175', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(`<circle cx="344" cy="75.4" r="4.2" fill="var(--seal)"/>`);
  b.push(cap(340, 68, 'f=0.8 → ρ=3.2', { mono: true, size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  b.push(cap(344, 56, '≥1 排队不稳定', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(150, 270, 'f=0.1 → ρ=0.4 安全', { size: 7.5 }));
  [[0, 120], [0.5, 260], [1.0, 400]].forEach(([f, x]) => b.push(cap(x, 252, String(f), { mono: true, size: 7, anchor: 'middle' })));
  [[1, 188.6], [2, 137], [3, 85.7]].forEach(([r, y]) => b.push(cap(114, y + 3, String(r), { mono: true, size: 7, anchor: 'end' })));
  b.push(cap(120, 286, 'λ=40 req/s · μ_inst=10 req/s（SLO 容量教学值）', { size: 8 }));

  // 右：三策略稳态
  b.push(gradCard(UID, 'panel', 430, 48, 254, 238, ST.panel));
  b.push(cap(446, 70, '三策略稳态（教学模型）', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(cap(446, 92, '轮转', { size: 9, weight: '650' }));
  b.push(cap(446, 106, 'h=0.8 · ρ_max=0.5 · 8 份 3 GiB', { mono: true, size: 8 }));
  b.push(cap(446, 132, '纯亲和（P→1，Q→2）', { size: 9, color: 'var(--seal-deep)' }));
  b.push(cap(446, 146, 'h=1.0 · ρ_max=3.2 · 2 份 768 MiB', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  b.push(cap(446, 172, 'gated 亲和（gate=0.7）', { size: 9 }));
  b.push(cap(446, 186, 'h=1.0 · ρ_max=0.8 · 8 份 3 GiB', { mono: true, size: 8 }));
  b.push(cap(446, 212, 'spill 25/32 ≈ 78.1% → 去重收益归零', { size: 8, color: 'var(--seal-deep)' }));
  b.push(cap(446, 230, '单前缀 KV = 3072×128 KiB = 384 MiB', { mono: true, size: 7.5 }));
  b.push(cap(446, 252, 'gate 买负载安全，不是容量去重', { size: 8.5 }));
  b.push(cap(446, 268, 'f 越大，去重越被 spill 吃掉', { size: 8 }));

  b.push(duo(UID, 'ok', 36, 300, 316, 48, 'f ≤ f* → 纯亲和', '全命中 + 去重 + 安全（f=0.1 → ρ=0.4）', '', '', { nameSize: 11, subSize: 8.5 }));
  b.push(duo(UID, 'rose', 368, 300, 316, 48, 'f > f* → gated/spill 或轮转', '保命中封顶负载放弃去重 / 接受 Q 类 miss', '', '', { nameSize: 11, subSize: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 352 324 H 368"/>`);
  b.push(easePulse('M 352 324 H 368', 0.6, 1.3));
  b.push(arrowHead(368, 324, 1, 0));
  b.push(cap(36, 368, '第三条路：共享存储让任何实例命中任何前缀（DeepInfer 3FS）——以取回带宽为代价同时保命中与负载', { size: 9 }));

  b.push(callout(36, 382, 648, '教学约定：每实例只驻留一个前缀、保留策略取「留多数派」（不是严格 LRU）；h=0.8 依赖这条约定'));
  b.push(cap(36, 424, 'load gate 教学简化：真实 gate 按实例作用不分前缀（llm-d TTFT 超限破该实例全部粘性亲和）；此处为保 Q 命中只封顶 P', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 442, '配置旋钮：prefixMinMatchLength（默认 0 禁用，按 128 字符 chunk 量子化）· kv_aware_threshold 2000 · llm-d TTFT load gate', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 458, b, { label: '临界热份额：热实例利用率 ρ_hot 等于 f 乘 λ 除 μ_inst 对 f 线性，gate 0.7 虚线与 f 星 0.175 垂线交点，本章 f 0.8 对应 ρ 3.2 大于等于 1 排队不稳定纯亲和必然过载，f 0.1 对应 0.4 安全；三策略稳态轮转 h0.8 ρmax0.5 八份 3GiB、纯亲和 h1.0 ρmax3.2 两份 768MiB、gated 亲和 h1.0 ρmax0.8 八份 spill 78.1% 去重归零；决策 f 小于等于 f 星纯亲和否则 gated 或轮转；教学约定每实例单前缀留多数派非严格 LRU' }).svg();
}

/* ============================================================
 * 6.2 §4 — Session affinity：8 轮 10.2×（升级）
 * ============================================================ */
function sessionAffinity() {
  const UID = 'c6j';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '会话亲和买的是「历史不重算」：8 轮差 10.2×', { size: 12.5, color: 'var(--ink-soft)' }));
  b.push(cap(36, 52, '第 k 轮历史 H_k = (k−1)×768 token；均匀放置每轮以 0.875 的概率重算历史', { size: 9 }));

  for (let k = 1; k <= 8; k++) {
    const x = 60 + (k - 1) * 76;
    const h = Math.max(2, (k - 1) * 768 * 0.018);
    b.push(`<rect class="sig-bar" style="--i:${((k - 1) * 0.15).toFixed(2)}" x="${x}" y="${(160 - h).toFixed(1)}" width="56" height="${h.toFixed(1)}" rx="3" fill="url(#${UID}-warm)"/>`);
    b.push(cap(x + 28, 174, `k=${k}`, { mono: true, size: 7, anchor: 'middle' }));
  }
  b.push(cap(60, 192, '历史总量 Σ H_k = 768×28 = 21504 token（等差级数 K(K−1)/2 = 28）', { mono: true, size: 8.5 }));

  b.push(barRow('固定同实例', 160, 210, 2048 * 0.021, `url(#${UID}-seal)`, '2048 token', 0, { weight: '650', valColor: 'var(--seal-deep)' }));
  b.push(barRow('每轮随机落点', 160, 240, 20864 * 0.021, '#c9c4b8', '20864 token', 0.3));
  b.push(cap(36, 278, '10.2× 差；折 prefill 时间（C_P=32983）：62.09 ms 对 632.56 ms，省 570.47 ms', { size: 9.5, color: 'var(--seal-deep)' }));
  b.push(cap(36, 296, '每轮均值 7.76 对 79.07 ms（理想线性值，不含排队与 decode）', { size: 9, color: 'var(--ink-faint)' }));

  b.push(duo(UID, 'ok', 36, 310, 316, 52, '第 8 轮 prompt 6144 token', 'KV 768 MiB ≤ 单卡 60 GiB 预算', '驻留可行', '', { nameSize: 10.5, subSize: 8.5, rightSize: 11 }));
  b.push(duo(UID, 'rose', 368, 310, 316, 52, '多网关副本：会话表须共享', '各副本独立存表 → 下一轮换实例', 'Redis', '或一致性哈希', { nameSize: 10.5, subSize: 8.5, rightSize: 12, hot: true }));

  b.push(callout(36, 374, 648, '亲和不是命中保证：引擎驱逐 / TTL 到期让固定实例也 miss；实例数 = 1 时两式相等（没有路由自由度）'));
  b.push(cap(36, 416, '实现：production-stack session · AIBrix session-affinity（Redis-backed）· llm-d session-affinity-scorer + previous_response_id', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 432, b, { label: '会话亲和复用：8 轮历史条按 k 减 1 乘 768 线性增长总量 21504 token，固定同实例总 prefill 2048 token 条对每轮随机落点 20864 token 条差 10.2 倍，折时间 62.09 对 632.56 毫秒省 570.47；第 8 轮 prompt 6144 token KV 768 MiB 在 60 GiB 预算内驻留可行；多网关副本会话表须共享 Redis 或一致性哈希否则亲和失效；驱逐与 TTL 让固定实例也 miss' }).svg();
}

/* ============================================================
 * 6.2 §5 — failureMode / fallback / retry 与超时（新增）
 * ============================================================ */
function fallbackRetry() {
  const UID = 'c6k';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '三个机制各管一段：EPP 失效、endpoint 失效、等多久放弃', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'rose', 36, 48, 208, 92, ST.rose));
  b.push(cap(52, 68, 'failureMode（EPP 失效）', { size: 10, weight: '650' }));
  b.push(cap(52, 88, 'FailClose 默认：拒绝请求', { size: 8.5 }));
  b.push(cap(52, 104, 'FailOpen：网关自选 endpoint', { size: 8.5 }));
  b.push(cap(52, 120, '代价：丢 98.14 ms 命中节省', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(gradCard(UID, 'cool', 258, 48, 208, 92, ST.cool));
  b.push(cap(274, 68, 'fallback（endpoint 失效）', { size: 10, weight: '650' }));
  b.push(cap(274, 88, 'EPP 同时返回单个备选', { size: 8.5 }));
  b.push(cap(274, 104, '首选失败 → 转 fallback', { size: 8.5 }));
  b.push(cap(274, 120, 'subset 空 → 503', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(gradCard(UID, 'warm', 480, 48, 204, 92, ST.warm));
  b.push(cap(496, 68, 'retry 的安全窗口', { size: 10, weight: '650' }));
  b.push(cap(496, 88, '已流出的 token 收不回', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(496, 104, '只在首 token 前 retry 安全', { size: 8.5 }));
  b.push(cap(496, 120, '每次冷 retry +98 ms', { size: 8.5 }));

  b.push(cap(36, 166, '超时是两项预算，不能混用同一个 timeout', { size: 10.5, weight: '650' }));
  b.push(`<line class="dia-edge strong" x1="120" y1="196" x2="660" y2="196"/>`);
  b.push(`<rect class="sig-bar" style="--i:0" x="120" y="190" width="7" height="12" rx="2" fill="url(#${UID}-seal)"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.2" x="129" y="190" width="531" height="12" rx="3" fill="url(#${UID}-warm)"/>`);
  b.push(cap(146, 184, 'prefill 0.133 s', { size: 8 }));
  b.push(cap(420, 184, 'decode 跨度 512 × 20 ms = 10.24 s', { size: 8.5, anchor: 'middle' }));
  b.push(cap(120, 216, '0', { mono: true, size: 7.5, anchor: 'middle' }));
  b.push(cap(656, 216, '10.37 s', { mono: true, size: 8, anchor: 'middle' }));
  b.push(`<path class="dia-edge" d="M 120 228 V 236 H 146 V 228" stroke="var(--seal)"/>`);
  b.push(cap(154, 240, 'TTFT SLO 0.5 s（教学值）：首 token 前的预算', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(`<path class="dia-edge" d="M 120 252 V 260 H 660 V 252"/>`);
  b.push(cap(390, 276, '总超时预算必须覆盖 10.37 s；per-try timeout × retry 次数 ≤ 总预算', { size: 8.5, anchor: 'middle' }));

  b.push(gradCard(UID, 'panel', 36, 292, 648, 66, ST.panel));
  b.push(cap(52, 312, 'retry 预算与 TTFT SLO 耦合：0.5 s 预算下最多 5 次冷 retry', { size: 9.5, weight: '650' }));
  for (let i = 0; i < 5; i++) {
    b.push(chip(52 + i * 110, 322, 100, 24, `冷 retry ${i + 1} · +98 ms`, 'var(--paper-raised)', '#c6c0af', { size: 7.5 }));
  }
  b.push(cap(608, 338, '≈ 0.5 s 撞 SLO', { size: 8.5, color: 'var(--seal-deep)' }));

  b.push(callout(36, 372, 648, '平台侧：Dynamo --migration-limit 默认 0（关）· 故障 worker 禁选 5 s · scale-down 不等 in-flight；AIBrix 先排空后删除'));
  b.push(cap(36, 414, 'KServe canary weight:0 做 dark deployment 会因 CDS+RDS 同时更新瞬断——先 weight:1 暖机再调比例', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 430, b, { label: '三个失效机制：failureMode 默认 FailClose 拒绝请求，FailOpen 网关自选丢 98.14 毫秒命中节省；fallback 是 EPP 返回的单个备选，subset 空 503；retry 只在首 token 前安全因为已流出 token 收不回，每次冷 retry 加 98 毫秒；时间轴 prefill 0.133 秒加 decode 512 乘 20 毫秒等于 10.24 秒总 10.37 秒，TTFT SLO 0.5 秒是另一项预算，0.5 秒下最多 5 次冷 retry；Dynamo 迁移上限默认 0 故障 worker 禁选 5 秒，AIBrix 先排空后删除' }).svg();
}

/* ============================================================
 * 6.2 §6 — 多集群：本地优先，溢出才跨（新增）
 * ============================================================ */
function multiCluster() {
  const UID = 'c6l';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '多集群路由：本地优先，溢出才跨集群', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'ok', 36, 48, 300, 120, ST.ok));
  b.push(cap(52, 68, '本地集群', { size: 11, weight: '650' }));
  b.push(cap(52, 88, 'prefix index 可见（approx 本地 / precise 按集群）', { size: 8.5 }));
  b.push(cap(52, 106, '命中：前缀 KV 就在本地实例', { size: 8.5 }));
  b.push(cap(52, 124, 'TTFT 34.9 ms（133.07 − 98.14）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  b.push(cap(52, 146, 'ρ 超 gate 才 spill 到远端', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'rose', 384, 48, 300, 120, ST.rose));
  b.push(cap(400, 68, '远端集群', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  b.push(cap(400, 88, '前缀状态对本集群 EPP 不可见', { size: 8.5 }));
  b.push(cap(400, 106, '跨集群落点 = 冷 miss，从头 prefill', { size: 8.5 }));
  b.push(cap(400, 124, '133.07 + RTT 10 = 143.1 ms', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  b.push(cap(400, 146, '代价约 4.1×（RTT 10 ms 为教学值）', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(`<path class="dia-edge dash" d="M 336 108 H 384"/>`);
  b.push(easePulse('M 336 108 H 384', 0.3, 1.4));
  b.push(arrowHead(384, 108, 1, 0));
  b.push(cap(360, 98, 'spill', { mono: true, size: 7.5, anchor: 'middle' }));

  b.push(cap(36, 186, '跨集群的 TTFT 代价', { size: 10.5, weight: '650' }));
  b.push(barRow('本地命中', 160, 196, 34.9 * 2.8, `url(#${UID}-ok)`, '34.9 ms', 0));
  b.push(barRow('跨集群冷启动', 160, 226, 143.1 * 2.8, `url(#${UID}-seal)`, '143.1 ms', 0.3, { weight: '650', valColor: 'var(--seal-deep)' }));

  b.push(gradCard(UID, 'sand', 36, 262, 208, 64, ST.sand));
  b.push(cap(52, 282, 'InferencePoolImport', { mono: true, size: 9 }));
  b.push(cap(52, 298, 'alpha v1.1.0 · controller 管', { size: 8 }));
  b.push(cap(52, 312, '非用户编写，实验组', { size: 8, color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'cool', 258, 262, 208, 64, ST.cool));
  b.push(cap(274, 282, 'Dynamo Global Router', { size: 9 }));
  b.push(cap(274, 298, 'v1.7 cross-pool + affinity', { size: 8 }));
  b.push(cap(274, 312, '每 graph 2 个 PoolRelay', { size: 8, color: 'var(--ink-faint)' }));
  b.push(gradCard(UID, 'warm', 480, 262, 204, 64, ST.warm));
  b.push(cap(496, 282, 'llm-d hot standby', { size: 9 }));
  b.push(cap(496, 298, '集群内 EPP 高可用', { size: 8 }));
  b.push(cap(496, 312, '不是多集群路由', { size: 8, color: 'var(--seal-deep)' }));

  b.push(callout(36, 338, 648, '共享存储路线可让远端也命中，代价是跨 DC 取 KV 带宽（inference 8.3：每 GPU 6.25 GB/s）——不是「共享存储一定好」'));
  b.push(cap(36, 380, '边界：Kueue MultiKueue（beta v0.9）是批作业多集群准入，不是 serving 请求路由——对象不同，不混', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 396, b, { label: '多集群路由本地优先：本地集群 prefix index 可见命中 TTFT 34.9 毫秒，远端集群前缀状态不可见跨集群落点是冷 miss 133.07 加 RTT 10 等于 143.1 毫秒约 4.1 倍，本地 ρ 超 gate 才 spill；三个机制 InferencePoolImport alpha controller 管、Dynamo Global Router v1.7 cross-pool 每 graph 2 个 PoolRelay、llm-d hot standby 是集群内 HA 不是多集群；共享存储可让远端命中代价是跨 DC 每 GPU 6.25 GB/s 带宽；Kueue MultiKueue 是批作业准入不是请求路由' }).svg();
}

/* ============================================================
 * 6.2 §7 — PD 路由 decode-first 两阶段（升级）
 * ============================================================ */
function pdTwoStage() {
  const UID = 'c6m';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'PD 路由：先选 decode，命中够大就省掉 prefill 那一跳', { size: 12.5, color: 'var(--ink-soft)' }));

  const steps = [
    ['sand', 48, 44, '请求 → disagg-profile-handler', '单 InferencePool + role 标签', 10],
    ['cool', 112, 44, '(1) decode-profile：选 D', 'KV 位置 + 负载', 10.5],
    ['rose', 176, 48, '(2) decider：D 上命中够大？', '够大就值得绕过 prefill', 10.5],
    ['warm', 248, 44, '(3) prefill-profile：选 P', '否：还有大段没缓存', 10.5],
    ['ok', 312, 44, '返回 P+D', 'decode sidecar 读 prefiller-host-port', 10.5],
  ];
  steps.forEach(([g, y, h, name, sub, ns], i) => {
    b.push(duo(UID, g, 36, y, 280, h, name, sub, '', '', { nameSize: ns, subSize: 7.5 }));
    if (i < 4) {
      const y1 = y + h, y2 = steps[i + 1][1];
      const d = `M 176 ${y1} V ${y2}`;
      b.push(`<path class="dia-edge strong" d="${d}"/>`);
      b.push(easePulse(d, i * 0.3, 0.9));
      b.push(arrowHead(176, y2, 0, 1));
    }
  });

  b.push(duo(UID, 'ok', 400, 176, 280, 48, '只发 D（省一跳 prefill + KV 传输）', 'cache-hot decode worker 绕过 prefill', '', '', { nameSize: 9.5, subSize: 7.5 }));
  b.push(`<path class="dia-edge strong" d="M 316 200 H 400"/>`);
  b.push(easePulse('M 316 200 H 400', 0.5, 1.0));
  b.push(arrowHead(400, 200, 1, 0));
  b.push(cap(358, 192, '是', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  b.push(cap(196, 240, '否', { size: 9, color: 'var(--ink-faint)' }));

  b.push(duo(UID, 'rose', 400, 280, 130, 52, 'P（prefill）', '算 KV', '', '', { nameSize: 10.5, subSize: 8 }));
  b.push(duo(UID, 'ok', 560, 280, 120, 52, 'D（decode）', '生成 → 流式回客户端', '', '', { nameSize: 10.5, subSize: 7 }));
  b.push(`<path class="dia-edge strong" d="M 530 306 H 560"/>`);
  b.push(easePulse('M 530 306 H 560', 1.2, 0.8));
  b.push(arrowHead(560, 306, 1, 0));
  b.push(cap(545, 298, 'NIXL', { mono: true, size: 7, anchor: 'middle' }));
  b.push(cap(400, 352, 'KV 数据面不经网关（NIXL 直传）；网关只走控制面', { size: 8.5 }));
  b.push(cap(400, 368, 'role 过滤是硬约束：P 请求不落 decode-only 实例', { size: 8.5 }));

  b.push(chip(36, 384, 208, 30, '决策数 ×2（D 先 P 后）', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 9 }));
  b.push(chip(258, 384, 208, 30, 'KV 不经网关，带宽不随 KV 长', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 9 }));
  b.push(chip(480, 384, 204, 30, 'role 过滤在 Filter 阶段', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 9 }));
  b.push(cap(36, 436, '引擎时序：vLLM nixlv2 两阶段（prefill 带 kv_transfer_params + max_tokens=1 抑制输出）；SGLang 并发（bootstrap 注入两请求）', { size: 8.5, color: 'var(--ink-faint)' }));
  b.push(cap(36, 454, 'EPP 延迟预算按两阶段计（6.1 的 t_epp ×2，机制推断非实测）；部署形态四套 CRD 归 cluster 5.3', { size: 8.5, color: 'var(--ink-faint)' }));

  return scene(720, 470, b, { label: 'PD 路由 decode-first 两阶段：请求到 disagg-profile-handler，先 decode-profile 选 D，decider 判 D 上命中是否够大，是则只发 D 省一跳 prefill 加 KV 传输，否则 prefill-profile 选 P 返回 P 加 D；decode sidecar 读 prefiller-host-port 撮合，P 算 KV 经 NIXL 直传 D，KV 数据面不经网关；决策数乘 2、role 过滤硬约束；vLLM 两阶段 max_tokens 1 抑制输出对 SGLang bootstrap 并发' }).svg();
}

/* ============================================================
 * 6.2 §8 — 健康检查与摘除（新增）
 * ============================================================ */
function healthRemoval() {
  const UID = 'c6n';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '健康摘除：让请求不去坏实例，不是让坏实例变好', { size: 12.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['sand', 36, 'readinessProbe 失败', '探针判定不健康'],
    ['cool', 202, 'EndpointSlice 摘除', 'pod 退出端点列表'],
    ['rose', 368, 'EPP 候选集收缩', '请求 reroute 到健康实例'],
    ['ok', 534, '容量还在', '故障恢复后回服务'],
  ];
  chain.forEach(([g, x, name, sub], i) => {
    b.push(duo(UID, g, x, 48, 148, 56, name, sub, '', '', { nameSize: 9.5, subSize: 8 }));
    if (i < 3) {
      const d = `M ${x + 148} 76 H ${x + 166}`;
      b.push(`<path class="dia-edge strong" d="${d}"/>`);
      b.push(easePulse(d, i * 0.35, 1.0));
      b.push(arrowHead(x + 166, 76, 1, 0));
    }
  });
  b.push(cap(36, 130, '另一条：livenessProbe 失败 → 重启容器（不是摘除）', { size: 9 }));

  b.push(gradCard(UID, 'panel', 36, 142, 648, 66, ST.panel));
  b.push(cap(52, 162, 'serving 特有的一环：metrics 层健康', { size: 10, weight: '650' }));
  b.push(cap(52, 182, 'EPP 拉引擎 metrics（KV 占用 / 队列 / 前缀事件）——断流或 stale 本身就是健康信号', { size: 8.5 }));
  b.push(cap(52, 198, 'AIBrix periodic pull + subscription cache 兼作此用；Dynamo 靠 register/deregister + discovery', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(duo(UID, 'cool', 36, 222, 316, 76, '摘除（从候选集移除）', '容量还在，恢复后回服务', '代价：ρ 上升', '候选少了，每台更忙', { nameSize: 11, subSize: 9, rightSize: 11 }));
  b.push(duo(UID, 'rose', 368, 222, 316, 76, 'scale-in（移除容量）', '要 grace / 迁移处理 in-flight', '代价：迁移重算', 'AIBrix 先排空后删除', { nameSize: 11, subSize: 9, rightSize: 11, hot: true }));

  b.push(chip(36, 314, 208, 30, 'crash：进程退出 / 通信域断', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 8.5 }));
  b.push(chip(258, 314, 208, 30, 'hang：活着不产出', 'var(--paper-sunk)', 'var(--rule)', { mono: false, size: 8.5 }));
  b.push(chip(480, 314, 204, 30, 'SDC：输出错，探检查不出', 'var(--seal-wash)', 'var(--seal)', { mono: false, size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(36, 364, 'SDC 归 training 7.3；故障 worker 禁选 5 s 防 retry 撞同一故障（§5）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(callout(36, 378, 648, '修复（重启/换卡）是后台慢机制，摘除 + rerouting 是前台快机制，冗余容量是两者之间的缓冲'));

  return scene(720, 418, b, { label: '健康摘除链路：readinessProbe 失败到 EndpointSlice 摘除到 EPP 候选集收缩请求 reroute 到健康实例，容量还在故障恢复后回服务；livenessProbe 失败走重启；metrics 断流或 stale 本身是健康信号；摘除代价是候选收缩后 ρ 上升，scale-in 代价是迁移重算需 grace；故障三分 crash hang SDC，SDC 探检查不出归 training 7.3；修复是后台慢机制摘除加 rerouting 是前台快机制冗余容量是缓冲' }).svg();
}

/* ============================================================
 * 6.3 §1 — 计量单位对齐：14.4×（新增）
 * ============================================================ */
function meteringUnit() {
  const UID = 'c6o';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '按请求数限流保护不了后端：计量单位要和资源消耗对齐', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(duo(UID, 'cool', 36, 48, 316, 64, 'chatbot 请求', '⟨1024 in, 256 out⟩', '1280 token', '轻负载', { nameSize: 12, subSize: 9, rightSize: 12 }));
  b.push(duo(UID, 'rose', 368, 48, 316, 64, 'agent 请求', '⟨16384 in, 2048 out⟩', '18432 token', '重负载', { nameSize: 12, subSize: 9, rightSize: 12, hot: true }));

  b.push(cap(36, 132, '同样放行 100 req/s，后端看到的 token 负载差 14.4 倍', { size: 10.5, weight: '650' }));
  b.push(barRow('100 chatbot', 160, 146, 12.8 * 2.5, '#c9c4b8', '12.8 万', 0));
  b.push(barRow('100 agent', 160, 176, 184 * 2.5, `url(#${UID}-seal)`, '184 万', 0.3, { weight: '650', valColor: 'var(--seal-deep)' }));
  b.push(cap(160, 206, '单位：万 token/s（GPU 算力与 KV 带宽都按 token 消耗，不按请求个数）', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(callout(36, 220, 648, '限流的计量单位必须与后端的资源消耗单位对齐——这就是按 token 限流的全部动机'));

  b.push(gradCard(UID, 'panel', 36, 260, 648, 96, ST.panel));
  b.push(cap(52, 280, '本章四件事', { size: 9.5, color: 'var(--ink-faint)' }));
  [['token 限流准入', 52], ['排队与 SLO', 208], ['多租户公平队列', 364], ['按资源归属计费', 520]].forEach(([t, x], i) => {
    b.push(chip(x, 290, 148, 30, t, 'var(--paper-raised)', i === 0 ? 'var(--seal)' : '#c6c0af', { mono: false, size: 9, color: i === 0 ? 'var(--seal-deep)' : 'var(--ink)' }));
  });
  b.push(cap(52, 340, '负载与 inference 9.1 同一组：chatbot 80 req/s + agent 20 req/s，每 GPU 服务率 35.6 req/s', { size: 8.5 }));

  return scene(720, 372, b, { label: '计量单位对齐：chatbot 请求 1280 token 对 agent 请求 18432 token，同样放行 100 req/s 时后端 token 负载 12.8 万对 184 万每秒差 14.4 倍，GPU 算力与 KV 带宽按 token 消耗不按请求个数，所以限流计量单位必须与资源消耗单位对齐；本章四件事 token 限流准入、排队与 SLO、多租户公平队列、按资源归属计费' }).svg();
}

/* ============================================================
 * 6.3 §2 — token bucket：突发与速率（升级）
 * ============================================================ */
function tokenBucket() {
  const UID = 'c6p';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, 'token bucket：r 管长期速率，b 管突发容忍', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'panel', 36, 48, 220, 160, ST.panel));
  b.push(cap(52, 68, '令牌桶', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(`<rect x="70" y="90" width="120" height="90" rx="8" fill="none" stroke="rgb(24 27 32 / 0.4)" stroke-width="1.4"/>`);
  b.push(`<rect x="70" y="120" width="120" height="60" rx="4" fill="url(#${UID}-seal)" opacity="0.45"/>`);
  b.push(`<path class="dia-edge" d="M130 66 V90"/>`);
  b.push(arrowHead(130, 90, 0, 1));
  b.push(easePulse('M130 66 V90', 0, 1.2));
  b.push(cap(140, 74, '补充 r = 10⁵ token/s', { size: 8 }));
  b.push(cap(196, 98, 'b = 2×10⁵', { mono: true, size: 8 }));
  b.push(cap(196, 150, '桶位 β', { size: 8 }));
  b.push(`<path class="dia-edge" d="M190 160 H240"/>`);
  b.push(arrowHead(240, 160, 1, 0));
  b.push(easePulse('M190 160 H240', 0.5, 1.2));
  b.push(cap(198, 176, '请求耗 k', { size: 8 }));
  b.push(cap(52, 196, '准入条件：β ≥ k（否则等待 / 429）', { size: 8.5, color: 'var(--seal-deep)' }));

  b.push(cap(280, 56, '命题 1（突发上界）：A(τ) ≤ b + r·τ', { mono: true, size: 9.5 }));
  b.push(chip(280, 66, 180, 24, 'τ=1 s → 3×10⁵ token', 'var(--paper-raised)', '#c6c0af', { size: 8 }));
  b.push(chip(470, 66, 180, 24, 'τ=10 s → 1.2×10⁶', 'var(--paper-raised)', '#c6c0af', { size: 8 }));
  b.push(cap(280, 108, '突发容忍窗 b/r = 2 s：b 买的是「以满速率多跑 2 秒」', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(280, 132, '命题 2（桶容量下界）：b ≥ k_max 是硬约束', { size: 9, weight: '650' }));
  b.push(cap(280, 148, 'b < k_max → 大请求永远凑不够令牌，持续 429', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(280, 164, 'Envoy 逐字「costs more than max_tokens remains rejected」', { size: 7.5 }));
  b.push(cap(280, 184, '空桶等待 w = (k−β)/r：agent k=18432 → 0.184 s', { size: 8.5 }));
  b.push(cap(280, 200, '大请求的等待与自身 token 成本成正比', { size: 8.5, color: 'var(--ink-faint)' }));

  b.push(gradCard(UID, 'cool', 36, 224, 316, 104, ST.cool));
  b.push(cap(52, 244, 'local：进程内桶', { size: 10, weight: '650' }));
  b.push(cap(52, 262, 'max_tokens(b) / tokens_per_fill / fill_interval(→r)', { size: 8 }));
  b.push(cap(52, 278, '无令牌 429 + x-envoy-ratelimited · Retry-After ≥1 s', { size: 8 }));
  b.push(cap(52, 294, '多副本陷阱：N 副本各持一桶 → 聚合 N× 配置值', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(52, 310, 'local_cluster_rate_limit 按副本缩放每请求成本拉回', { size: 8 }));
  b.push(gradCard(UID, 'warm', 368, 224, 316, 104, ST.warm));
  b.push(cap(384, 244, 'global：外部计数服务', { size: 10, weight: '650' }));
  b.push(cap(384, 262, 'descriptor（tenant_id/model_name）查计数，超限 429', { size: 8 }));
  b.push(cap(384, 278, '计数集中（AIBrix Redis 共享 counter）跨副本一致', { size: 8 }));
  b.push(cap(384, 294, '代价：每请求一次 RLS 往返', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(384, 310, 'failure_mode_deny 决定故障时 fail-closed / fail-open', { size: 8 }));

  b.push(callout(36, 340, 648, '按 LLM token 计费：把每请求成本设成该请求的 token 数；Agent Router 从响应元数据取用量，响应完成后才计费'));
  b.push(cap(36, 382, '漏桶对照：输出整形成恒定 r，压低到达方差（§3 的 Kingman 红利）；b=0 则每个请求都被拒', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 400, 'Agent Router 原 Envoy AI Gateway（2026-09-10 入 AAIF 更名，CRD/API group/CLI 不改名）；KServe 0.21 docs 仍旧名', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 416, b, { label: 'token bucket 令牌桶：补充速率 r 等于 10 的 5 次方 token 每秒，容量 b 等于 2 乘 10 的 5 次方，准入条件桶位 β 大于等于请求成本 k；命题 1 突发上界 A τ 小于等于 b 加 r τ，1 秒窗 3 乘 10 的 5 次方、10 秒窗 1.2 乘 10 的 6 次方，突发容忍窗 b 除 r 等于 2 秒；命题 2 桶容量下界 b 大于等于 k_max 否则大请求持续 429，空桶等待 agent k 18432 除 10 的 5 次方等于 0.184 秒；local 进程内桶多副本 N 倍陷阱对 global 外部计数服务 Redis 共享；Agent Router 响应完成后计费' }).svg();
}

/* ============================================================
 * 6.3 §3 — 两级排队：限流准入 → 引擎排队（升级）
 * ============================================================ */
function twoLevelQueue() {
  const UID = 'c6q';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '两级排队：延迟从引擎队列搬到限流队列，持续过载必须拒绝', { size: 12.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['sand', 48, 44, '请求到达（成本 k · 速率 d）', '租户 B：r_B = b_B = 368640', 9.5],
    ['rose', 112, 52, '限流准入 token bucket', 'β ≥ k 准入，否则等待 / 429', 10.5],
    ['cool', 196, 52, '引擎排队 W_q', 'ρ = λ_adm/μ · 正常 ρ ≈ 0.702', 10.5],
    ['ok', 280, 44, 'GPU 服务（1/μ ≈ 0.028 s）', 'W_q ≈ 0.066 s · W_soj ≈ 0.094 s', 10],
  ];
  chain.forEach(([g, y, h, name, sub, ns], i) => {
    b.push(duo(UID, g, 36, y, 240, h, name, sub, '', '', { nameSize: ns, subSize: 7.5 }));
    if (i < 3) {
      const y1 = y + h, y2 = chain[i + 1][1];
      const d = `M 156 ${y1} V ${y2}`;
      b.push(`<path class="dia-edge strong" d="${d}"/>`);
      b.push(easePulse(d, i * 0.4, 1.0));
      b.push(arrowHead(156, y2, 0, 1));
    }
  });

  b.push(duo(UID, 'rose', 340, 112, 180, 52, '拒绝（429 + Retry-After）', 'η_rej = 1 − r/d · d=2r → 50%', '', '', { nameSize: 9.5, subSize: 7.5 }));
  b.push(`<path class="dia-edge strong" d="M 276 138 H 340"/>`);
  b.push(easePulse('M 276 138 H 340', 0.5, 1.2));
  b.push(arrowHead(340, 138, 1, 0));
  b.push(cap(340, 184, '持续过载 d > r：排队没有稳态（命题 3）', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(340, 200, '积压 B(t) = (d−r)t 线性涨，队首等待 B/r → ∞', { size: 8.5 }));
  b.push(cap(340, 216, '过载 10 s → 积压 3.6864×10⁶ token', { mono: true, size: 8 }));
  b.push(cap(340, 232, '排空要 10 s，且过载不停就继续涨', { size: 8 }));

  b.push(gradCard(UID, 'panel', 340, 252, 344, 138, ST.panel));
  b.push(cap(356, 272, '三态各管一段', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(cap(356, 292, '① d ≤ r：透明无感，全准入', { size: 8.5 }));
  b.push(cap(356, 310, '② 突发 ≤ b：桶吸收，零 SLO 损失', { size: 8.5 }));
  b.push(cap(356, 326, 'B 突发 2× 持续 1 s：超额 368640 恰等于 b_B', { mono: true, size: 8 }));
  b.push(cap(356, 342, '满桶吸收全部突发，零拒绝零等待，1 s 回填', { size: 8 }));
  b.push(cap(356, 360, '③ 持续过载：必须拒绝（调大 b 救不了）', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(356, 376, 'b = r × τ_burst 买「τ_burst 秒 2× 突发不伤 SLO」', { size: 8 }));

  b.push(cap(36, 412, '准入整形：λ_adm = min(λ, r/E[k])，把 ρ 压在 attainment 上界 0.722 之下', { size: 9.5 }));
  b.push(cap(36, 430, '每 GPU 上限 r_cap = 0.722×35.6×4710.4 ≈ 1.21×10⁵ token/s；4 GPU 合计 4.84×10⁵ ≥ 总需求 4.71×10⁵', { size: 9.5 }));
  b.push(cap(36, 448, '漏桶整形的方差红利：c_a² 从 1 压到近 0，Kingman 因子 0.874 → 0.374，同 ρ 等待 ×0.428', { size: 9.5 }));
  b.push(callout(36, 462, 648, '限流的两重 SLO 价值：把 ρ 压在延迟极点之下；把引擎尾延迟爆炸换成边缘的显式拒绝（拒绝率成为独立 SLO）'));

  return scene(720, 502, b, { label: '两级排队：请求到达成本 k 速率 d，限流准入 token bucket β 大于等于 k 准入否则等待或 429，准入后引擎排队 W_q 利用率 ρ 等于 λ_adm 除 μ 正常约 0.702，GPU 服务 1 除 μ 约 0.028 秒 W_q 约 0.066 秒；拒绝分支 η_rej 等于 1 减 r 除 d，d 等于 2r 拒 50%；持续过载积压 B t 等于 d 减 r 乘 t 线性涨过载 10 秒积压 3.6864 乘 10 的 6 次方排空 10 秒；三态 d 小于等于 r 透明、突发小于等于 b 桶吸收零损失、持续过载必须拒绝；准入整形把 ρ 压在 0.722 下漏桶整形方差因子 0.874 到 0.374 等待乘 0.428' }).svg();
}

/* ============================================================
 * 6.3 §4 — 多模型 DRF 主导份额（升级）
 * ============================================================ */
function drfMultiModel() {
  const UID = 'c6r';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '多模型 DRF：资源换成每模型的 token 速率容量，平分主导份额', { size: 12.5, color: 'var(--ink-soft)' }));
  b.push(cap(36, 52, '两模型容量各 10×10⁴ token/s；A 每单位需求 ⟨2,1⟩、B ⟨1,2⟩（×10⁴）', { size: 9 }));

  b.push(cap(120, 83, '模型 1', { size: 8.5, anchor: 'end' }));
  b.push(`<rect class="sig-bar" style="--i:0" x="130" y="72" width="187" height="18" rx="3" fill="url(#${UID}-seal)"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.2" x="320" y="72" width="93" height="18" rx="3" fill="#c9c4b8"/>`);
  b.push(cap(421, 84, '10/10 饱和', { mono: true, size: 8 }));
  b.push(cap(120, 113, '模型 2', { size: 8.5, anchor: 'end' }));
  b.push(`<rect class="sig-bar" style="--i:0.4" x="130" y="102" width="93" height="18" rx="3" fill="url(#${UID}-seal)"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.6" x="226" y="102" width="187" height="18" rx="3" fill="#c9c4b8"/>`);
  b.push(cap(421, 114, '10/10 饱和', { mono: true, size: 8 }));
  b.push(cap(130, 136, '朱砂 = 租户 A（chatbot）· 灰 = 租户 B（agent）', { size: 8 }));
  b.push(cap(130, 152, 'progressive filling 同速率填充：3x ≤ 10 → x = 10/3 ≈ 3.33 单位', { size: 8.5 }));

  b.push(duo(UID, 'rose', 36, 170, 316, 52, 's_A = s_B = 2/3', 'A 看模型 1（6.67/10）· B 看模型 2', '主导份额拉平', '', { mono: true, nameSize: 12, subSize: 8.5, rightSize: 10.5, hot: true }));
  b.push(duo(UID, 'cool', 368, 170, 316, 52, '与 2.4 的 9 CPU/18 GB 例结构相同', '各 2/3 —— 资源换成模型容量向量', '', '', { nameSize: 10.5, subSize: 8.5 }));
  b.push(`<path class="dia-edge strong" d="M 352 196 H 368"/>`);
  b.push(easePulse('M 352 196 H 368', 0.5, 1.3));
  b.push(arrowHead(368, 196, 1, 0));
  b.push(cap(36, 242, '终态 A ⟨6.67, 3.33⟩ · B ⟨3.33, 6.67⟩（×10⁴ token/s），两模型容量同时饱和', { size: 9 }));

  b.push(cap(36, 266, '加权 DRF = 付费分层：均衡 s_i/w_i；w_A=1、w_B=2 → B 的主导份额是 A 的 2 倍', { size: 9.5 }));
  b.push(cap(36, 284, '平台旋钮：Kueue fairSharing.weight / Volcano queue weight（2.4 §6）；网关侧对应租户配额权重', { size: 9.5 }));
  b.push(cap(36, 302, 'AIBrix fairness vtc-basic + Redis 共享 counter；llm-d flowControl：priority band + fairness + 概率准入', { size: 9.5 }));
  b.push(callout(36, 316, 648, 'DRF 管「容量怎么分」，flowControl/vtc 管「准入怎么排」：过载按概率丢弃，把拒绝分数平滑成概率准入'));
  b.push(cap(36, 358, '两层配额正交：批侧 ResourceQuota→ClusterQueue→Cohort 决定实例拿几张卡；网关侧 token 速率配额 + 桶管请求准入', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 376, '批侧卡够，网关侧仍可能因 token 配额耗尽被 429——两道墙各管各的；守恒 Σa_i ≤ Σq_quota,i（2.2 式 2）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 392, b, { label: '多模型 DRF：两模型容量各 10 乘 10 的 4 次方 token 每秒，租户 A 单位需求 2 1 B 1 2，progressive filling 同速率填充 3x 小于等于 10 得 x 等于 10 除 3 约 3.33，模型 1 条 A 6.67 B 3.33、模型 2 条 A 3.33 B 6.67 两模型 10 比 10 同时饱和，s_A 等于 s_B 等于 2 3 主导份额拉平，与 2.4 的 9 CPU 18 GB 例结构相同；加权 DRF 付费分层 w_A 1 w_B 2；批侧配额与网关侧 token 配额两层正交' }).svg();
}

/* ============================================================
 * 6.3 §5 — 网关优先级：请求级 vs Pod 级（新增）
 * ============================================================ */
function priorityBoundary() {
  const UID = 'c6s';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '网关优先级插的是准入队列，不是 GPU', { size: 12.5, color: 'var(--ink-soft)' }));

  b.push(gradCard(UID, 'cool', 36, 48, 316, 140, ST.cool));
  b.push(cap(52, 68, '请求级（网关）', { size: 11, weight: '650' }));
  b.push(chip(240, 56, 96, 22, '延迟工具', 'var(--paper-raised)', '#aebcd2', { mono: false, size: 8.5 }));
  [['对象', '请求：无状态、可重发'], ['代价', '客户端重试一次往返'], ['粒度', '单请求独立，无 gang 搁浅'], ['作用', '高优请求先准入']].forEach(([k, v], i) => {
    const y = 92 + i * 22;
    b.push(cap(52, y, k, { size: 9, weight: '650' }));
    b.push(cap(100, y, v, { size: 8.5 }));
  });
  b.push(gradCard(UID, 'rose', 368, 48, 316, 140, ST.rose));
  b.push(cap(384, 68, 'Pod 级（批侧抢占）', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  b.push(chip(572, 56, 96, 22, '吞吐工具', 'var(--seal-wash)', 'var(--seal)', { mono: false, size: 8.5, color: 'var(--seal-deep)' }));
  [['对象', 'Pod：占 GPU、有 checkpoint'], ['代价', 'grace + 重排队 + 重启 + 丢进度'], ['粒度', '须整组抢占才免搁浅'], ['作用', '吞吐/公平工具，不是延迟工具']].forEach(([k, v], i) => {
    const y = 92 + i * 22;
    b.push(cap(384, y, k, { size: 9, weight: '650' }));
    b.push(cap(432, y, v, { size: 8.5 }));
  });

  b.push(gradCard(UID, 'panel', 36, 200, 648, 76, ST.panel));
  b.push(cap(52, 220, '准入排序怎么起作用', { size: 9.5, color: 'var(--ink-faint)' }));
  b.push(chip(52, 230, 200, 26, '高优请求在 flowControl 排前', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 8.5 }));
  b.push(chip(262, 230, 180, 26, '过载时低优先被 shed', 'var(--paper-raised)', '#c6c0af', { mono: false, size: 8.5 }));
  b.push(chip(452, 230, 216, 26, 'sheddable（priority<0）无 server 满足 SLO → 拒绝', 'var(--seal-wash)', 'var(--seal)', { mono: false, size: 7.5, color: 'var(--seal-deep)' }));
  [['M 252 243 H 262', 0.2], ['M 442 243 H 452', 0.7]].forEach(([d, delay]) => {
    b.push(`<path class="dia-edge strong" d="${d}"/>`);
    b.push(easePulse(d, delay, 1.1));
  });
  b.push(cap(52, 268, 'priority ≥ 0 的请求 fallback 到最小 SLO deficit（llm-d latency-predictor well-lit path）', { size: 8.5 }));

  b.push(callout(36, 288, 648, '优先级不借配额：每租户桶独立，高优租户配额耗尽照样 429；要跨租户借容量走公平队列（§4）或配额借用'));
  b.push(cap(36, 330, 'InferenceObjective（llm-d.ai/v1，priority + poolRefs/poolSelector）承接 GIE 已移除的 InferenceModel', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 348, 'ResourceQuota 的 PriorityClass scope 限制高优 Pod 创建，防租户滥用抢占（2.2）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 364, b, { label: '网关优先级是请求准入排序不是 GPU 抢占：请求级对象是无状态可重发的请求、代价是客户端重试一次往返、单请求独立无 gang 搁浅、是延迟工具；Pod 级对象是占 GPU 有 checkpoint 的 Pod、代价是 grace 加重排队加重启加丢进度、须整组抢占才免搁浅、是吞吐公平工具；高优请求在 flowControl 排前过载时低优被 shed，sheddable priority 小于 0 无 server 满足 SLO 直接拒绝，priority 大于等于 0 fallback 最小 SLO deficit；优先级不借配额每租户桶独立' }).svg();
}

/* ============================================================
 * 6.3 §6 — 成本按资源归属：交叉补贴（升级）
 * ============================================================ */
function costAttribution() {
  const UID = 'c6t';
  const b = [];
  b.push(defsAll(UID));
  b.push(cap(36, 28, '成本按资源归属：平摊会让轻负载补贴重负载', { size: 12.5, color: 'var(--ink-soft)' }));
  b.push(cap(36, 52, 'GPU 时价 2 USD/GPU-h（教学）· prefill 池 4 卡 = 8 USD/h · decode 池 45 卡 = 90 USD/h · 合计 98', { size: 9 }));

  b.push(cap(120, 83, 'chatbot', { size: 8.5, anchor: 'end' }));
  b.push(`<rect class="sig-bar" style="--i:0" x="130" y="72" width="11" height="18" rx="2" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.15" x="144" y="72" width="9" height="18" rx="2" fill="var(--ink)"/>`);
  b.push(cap(162, 84, '6.512 USD/h（8×0.454 + 90×0.032）', { mono: true, size: 8 }));
  b.push(cap(120, 113, 'agent', { size: 8.5, anchor: 'end' }));
  b.push(`<rect class="sig-bar" style="--i:0.3" x="130" y="102" width="13" height="18" rx="2" fill="#cbb98d"/>`);
  b.push(`<rect class="sig-bar" style="--i:0.45" x="146" y="102" width="261" height="18" rx="3" fill="var(--ink)"/>`);
  b.push(cap(415, 114, '91.488 USD/h（8×0.546 + 90×0.968）', { mono: true, size: 8 }));
  b.push(cap(130, 136, '赭 = prefill 按 FLOPs 份额（45.4% / 54.6%）· 墨 = decode 按 KV 份额（3.2% / 96.8%）· 合计 98 守恒', { size: 8 }));

  b.push(cap(36, 160, '折单位成本（USD/M tokens）：chatbot 368.64 M/h · agent 1327.1 M/h', { size: 9 }));
  b.push(barRow('chatbot 归属', 160, 178, 0.0177 * 3000, `url(#${UID}-seal)`, '0.0177', 0.6, { valColor: 'var(--seal-deep)' }));
  b.push(barRow('平摊', 160, 208, 0.0578 * 3000, '#c9c4b8', '0.0578', 0.8));
  b.push(barRow('agent 归属', 160, 238, 0.0689 * 3000, 'var(--ink)', '0.0689', 1.0));
  b.push(cap(420, 190, 'agent 每 token 成本', { size: 8.5 }));
  b.push(cap(420, 204, '= chatbot 的 3.9 倍', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(420, 232, 'chatbot 平摊/归属 = 3.3×', { size: 8.5, color: 'var(--seal-deep)' }));
  b.push(cap(420, 246, 'agent 平摊/归属 = 0.84×', { size: 8.5 }));
  b.push(cap(420, 260, '→ chatbot 补贴 agent', { size: 8.5, color: 'var(--seal-deep)', weight: '650' }));

  b.push(callout(36, 276, 648, '成本须按资源消耗结构归属：agent 贡献 54.6% prefill FLOPs、96.8% decode KV，按 token 数平摊抹掉了这个结构'));
  b.push(cap(36, 318, '与 DRF 同源：按主导资源份额分容量、分成本，而不是按单一标量（token 数）平摊', { size: 9.5 }));
  b.push(cap(36, 336, '归属规则非唯一（也可按 GPU·时间或段独立 sizing）；真实 TCO 还须加存储/网络/运维，本章只计 GPU 租金', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 354, '治理三件各管一段：配额（管多少，tenant×model 二维桶）· 计量（用多少）· 路由（去哪里，InferenceModelRewrite canary）', { size: 9, color: 'var(--ink-faint)' }));
  b.push(cap(36, 372, '成本通式（inference 9.1 式 12）：USD/M = (u_P·n_P + u_D·n_D)/(Ṫ/10⁶) = 98/1695.7 = 0.0578（Ṫ=471040 token/s）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 388, b, { label: '成本按资源归属：GPU 时价 2 USD 每卡每小时，prefill 池 4 卡 8 USD 每小时、decode 池 45 卡 90，chatbot 条 8 乘 0.454 加 90 乘 0.032 得 6.512，agent 条 8 乘 0.546 加 90 乘 0.968 得 91.488 合计 98 守恒；单位成本 chatbot 归属 0.0177、平摊 0.0578、agent 归属 0.0689 USD 每百万 token，agent 是 chatbot 3.9 倍，chatbot 平摊为归属 3.3 倍 agent 0.84 倍即 chatbot 补贴 agent；与 DRF 同源按主导资源份额分成本' }).svg();
}

/* ============ 注册表（afterHeading 精确命中一行） ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 1\. /,
    title: '落点不对称：同一条请求差 98 ms 命中 / 248 ms 排队',
    svg: landingAsymmetry,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 2\. /,
    title: 'InferencePool：圈出一组实例，每个端口一个 endpoint',
    svg: inferencePool,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 3\. /,
    title: 'EPP 经 ext_proc 外挂决策：lwepp 只是 round-robin 参考',
    svg: eppExtProc,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 4\. /,
    title: 'Filter→Score→Pick：负载升高后亲和被压倒（0.505→0.390）',
    svg: filterScorePick,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 5\. /,
    title: '2 ms 决策开销只需 66 token 命中回本；队列避免 248 ms',
    svg: decisionLatency,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 6\. /,
    title: '网关级命中放大 85.87 ms（毛比 42.9× / 净比 41.9）',
    svg: hitAmplification,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 1\. /,
    title: '两层调度：网关选实例，引擎选 iteration',
    svg: twoLayerScheduling,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 2\. /,
    title: '策略按信号分类：名字随平台漂移，随机化治 herd',
    svg: strategyCatalog,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 3\. /,
    title: '临界热份额 f*=0.175：f=0.8 时纯亲和必然过载',
    svg: criticalHotShare,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 4\. /,
    title: '会话亲和：8 轮 2048 对 20864 token（10.2×）',
    svg: sessionAffinity,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 5\. /,
    title: 'FailClose/FailOpen、fallback 单备选、retry 只在首 token 前',
    svg: fallbackRetry,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 6\. /,
    title: '多集群：跨集群冷 miss 143.1 ms，本地优先溢出才跨',
    svg: multiCluster,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 7\. /,
    title: 'PD 路由 decode-first：命中够大就省掉 prefill 那一跳',
    svg: pdTwoStage,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 8\. /,
    title: '健康摘除 ≠ scale-in：候选集收缩，容量还在',
    svg: healthRemoval,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 1\. /,
    title: '同样 100 req/s，token 负载差 14.4 倍',
    svg: meteringUnit,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 2\. /,
    title: 'token bucket：r 管速率、b 管突发，b ≥ k_max',
    svg: tokenBucket,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 3\. /,
    title: '两级排队：持续过载必须拒绝（d=2r 拒 50%）',
    svg: twoLevelQueue,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 4\. /,
    title: '多模型 DRF：s_A = s_B = 2/3，两模型同时饱和',
    svg: drfMultiModel,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 5\. /,
    title: '网关优先级插准入队列，不插 GPU；优先级不借配额',
    svg: priorityBoundary,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 6\. /,
    title: '成本归属：agent 0.0689 对 chatbot 0.0177 USD/M',
    svg: costAttribution,
  },
];
