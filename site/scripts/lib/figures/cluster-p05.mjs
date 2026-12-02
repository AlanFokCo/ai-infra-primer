// cluster P5（05-serving-platform）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + 软阴影 + 左名右值双栏 + 朱砂 callout + sig-bar 生长条 + 缓动脉冲）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 1.2。
// 图内文字讲人话：标签用日常描述，数字保留；内容（数字/shape/机制）源自章节原文。
// census（无语言围栏 0 计）：5.3 block0 DisaggregatedSet / block1 Dynamo 三平面；5.4 block0 多模型放置。
//   5.1/5.2/5.4 的 yaml 与 5.1/5.2 的 ```text 围栏带语言 → 管线逐字保留（非 census 块），签名图走 afterHeading。
// 签名插入：5.1 §3 双轨 CRD / §4 runtime 边界 / §5 部署模式 / §6 canary / §7 存储路径；
//           5.2 §3 指标接线 / §4 KEDA-HPA / §5 break-even / §6 冷启动 / §7 LWS group / §8 drain / §9 planner；
//           5.3 §2 四形态 / §4 格点 / §5 RDMA-TCP / §6 运维选型；5.4 §2 参考栈 / §3 AIBrix / §4 LoRA 编排 / §6 存储带宽。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

// 缓动脉冲（spline 配速：端点慢中段快），沿手工路径；reduced-motion 由 CSS 隐藏 dia-pulse
const easePulse = (d, delay, dur = 1.8) =>
  `<circle class="dia-pulse" r="4" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyTimes="0;1" keySplines="0.4 0 0.2 1" path="${d}"/></circle>`;

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 左名/右值双栏卡（扫读主单元）
const dualCard = (UID, g, x, y, w, h, stroke, name, sub, val, valSub, hot = false) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9.5">${sub}</text>`);
  if (val) out.push(`<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${val}</text>`);
  if (valSub) out.push(`<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${valSub}</text>`);
  return out.join('');
};

// 设计化 callout（取代密集 monospace dump）
const callout = (x, y, w, t, { h = 26, size = 10, tone = 'seal' } = {}) => {
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  return `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>` +
    cap(x + 12, y + (h === 26 ? 17 : 16), t, { size, color });
};

// 生长条（sig-bar）+ 右端值标签
const growBar = (x, y, w, fill, i, h = 14) =>
  `<rect class="sig-bar" style="--i:${i.toFixed(2)}" x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${fill}"/>`;

/* ============================================================
 * 5.1 §3（afterHeading）— 双轨 CRD：LLMISVC 自动建网关链路（签名）
 * ============================================================ */
function dualTrackCrd() {
  const UID = 'c5a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '双轨 CRD：LLMInferenceService 建在 llm-d 上，声明 router 就自动建出整条网关链路', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：predictive 轨（渐变面板 + 三组件子卡）
  body.push(gradCard(UID, 'panel', 36, 48, 268, 96, '#cbb98d'));
  body.push(cap(52, 70, 'InferenceService v1beta1', { size: 11, weight: '650' }));
  [['predictor', 52, 76], ['transformer', 136, 84], ['explainer', 228, 60]].forEach(([t, x, w]) => {
    body.push(`<rect x="${x}" y="80" width="${w}" height="24" rx="6" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
    body.push(cap(x + w / 2, 96, t, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(52, 120, 'predictive 轨：LLM 只到基础单节点', { size: 9 }));
  body.push(cap(52, 136, '多节点走 Ray；SGLang 须自定义 runtime', { size: 9, color: 'var(--ink-faint)' }));

  // 右：LLM 主线轨
  const llm = node({ id: 'llm', x: 340, y: 48, w: 344, h: 56, role: 'proj', title: 'LLMInferenceService（LLM 主线轨）', sub: 'serving.kserve.io/v1alpha2 · 声明 spec.router', titleSize: 12.5, subSize: 8.5 });
  nodes.push(llm); body.push(llm.svg);
  // 竖直 trunk 到分发点，再扇出四件（避免连线横穿左面板与文字）
  body.push(`<path class="dia-edge strong" d="M512 104 V166"/>`);
  body.push(easePulse('M512 104 V166', 0, 1.0));
  body.push(cap(524, 140, 'controller watch-reconcile', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(524, 156, '自动创建下面四件', { size: 9, color: 'var(--ink-faint)' }));

  const fan = [
    ['gw', 36, 'Gateway', '入口（Gateway API）', 'proj'],
    ['rt', 200, 'HTTPRoute', '加权分流到各版本池（§6）', 'data'],
    ['pool', 364, 'InferencePool', '替代 Service 作 backend', 'attn'],
    ['epp', 528, 'EPP / Scheduler', '智能选端点（6.1/6.2）', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 186, w: 150, h: 52, role, title, sub, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  fan.forEach((n, i) => {
    body.push(edge([512, 166], n, { nodes, portTo: n.top, pulse: true, dur: 1.2, delay: 0.3 + i * 0.3, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
  });
  body.push(cap(36, 258, 'InferencePool 用 selector 选引擎 pod（llm-d.ai/role 标签）；canary 每版本一个池', { size: 9, color: 'var(--ink-faint)' }));

  // 引擎 workload 三形态
  body.push(zone({ x: 36, y: 272, w: 648, h: 84, label: '引擎 workload（spec 字段触发）' }));
  const wl = [
    ['dep', 52, 'Deployment 单节点', 'spec.template', 'data'],
    ['lws', 264, 'LeaderWorkerSet 多节点', 'spec.worker 触发', 'cache'],
    ['pd', 480, 'prefill + decode 两池', 'spec.prefill（5.3）', 'attn'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 298, w: 196, h: 44, role, title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  // selector 选 zone 内全部引擎 pod（箭头落在 zone 顶边 Deployment/LWS/两池之间的空隙，不特指某一形态）
  body.push(edge(fan[2], [470, 272], { nodes, portFrom: [439, 238], pulse: true, dur: 1.1, delay: 1.5, uid: UID, eid: 'sel' }));
  body.push(arrowHead(470, 272, 0, 1));
  body.push(cap(480, 268, 'selector 选 zone 内全部引擎 pod', { size: 8, color: 'var(--ink-faint)' }));

  body.push(callout(36, 372, 648, '依赖前置：Gateway API + GIE（InferencePool + EPP）+ LWS —— 缺任一 CRD/controller，调谐不出完整链路'));
  body.push(cap(36, 418, '双轨按 workload 分流，不是新旧替代：predictive 模型仍走 InferenceService', { size: 9.5 }));
  body.push(cap(36, 436, '多 GPU、高吞吐、要 PD 分离的 LLM → LLMInferenceService；传统 ML 模型不提供 transformer/explainer 那套组件', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 454, 'InferencePool v1 自 GIE v1.0.0（2025-09-09）GA；EPP 经 Envoy ext-proc 挂到 Gateway 选端点', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 470, body, { label: 'KServe 双轨 CRD：InferenceService v1beta1 走 predictive 轨 predictor transformer explainer，LLM 仅基础单节点；LLMInferenceService v1alpha2 建在 llm-d 上，controller 自动创建 Gateway HTTPRoute InferencePool EPP 四子资源，引擎 workload 由 spec.template Deployment、spec.worker LeaderWorkerSet、spec.prefill 两池触发；依赖 Gateway API 加 GIE 加 LWS' }).svg();
}

/* ============================================================
 * 5.1 §4（afterHeading）— 内置 runtime 仅 vLLM + 两条多节点路径
 * ============================================================ */
function runtimeBoundary() {
  const UID = 'c5n';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '内置 generative runtime 只有 vLLM 系：SGLang 不在里面，须自定义', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 648, 40, '#cbb98d'));
  body.push(cap(52, 73, '核实：v0.21.0 的 config/runtimes 15 个 yaml、v0.14.0 10 个，均无 kserve-sglangserver；docs 全版本零 sglang 命中', { size: 9.5 }));

  const rt = [
    ['kserve-vllmserver', 'python -m vllm.entrypoints.openai.api_server', '镜像 vllm/vllm-openai；无 GPU 请求改 CPU 版'],
    ['kserve-huggingfaceserver', 'vLLM backend', '不支持的模型回退 HF backend'],
    ['kserve-huggingfaceserver-multinode', '多节点变体', '同上，多节点接线'],
  ];
  rt.forEach(([name, cmd, sub], i) => {
    const y = 104 + i * 56;
    body.push(dualCard(UID, 'warm', 36, y, 648, 48, '#cbb98d', name, cmd, '', sub));
  });

  body.push(callout(36, 280, 648, '坑：凭「vLLM/SGLang 都是主流引擎」推断两者都内置，写 modelFormat: SGLang 会调谐不出容器', { h: 26 }));
  body.push(cap(36, 322, '规避：SGLang 自定义 ServingRuntime（自己声明镜像与启动命令），或经 llm-d / Dynamo / AIBrix 这类引擎中立平台', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 350, '多节点也分两条路径，互不通用：', { size: 10.5, weight: '650' }));
  body.push(dualCard(UID, 'cool', 36, 362, 316, 56, '#aebcd2', 'InferenceService → Ray', 'head pod + workers', '仅 Standard', '无 autoscaling · RWX PVC · 仅 nccl', true));
  body.push(dualCard(UID, 'warm', 368, 362, 316, 56, '#cbb98d', 'LLMInferenceService → LWS', 'spec.worker 触发', 'LLM 主线', 'gang 组编排（5.2/5.3）'));

  return scene(720, 434, body, { label: 'KServe 内置 generative runtime 仅 vLLM 系：config/runtimes v0.21.0 15 个 v0.14.0 10 个均无 sglang；kserve-vllmserver 启动命令与镜像、kserve-huggingfaceserver 回退 HF、kserve-huggingfaceserver-multinode 多节点变体；SGLang 须自定义 ServingRuntime 或经引擎中立平台；多节点 InferenceService 走 Ray 仅 Standard 无 autoscaling RWX 仅 nccl，LLMInferenceService 走 LWS，两条路径不通用' }).svg();
}

/* ============================================================
 * 5.1 §5（afterHeading）— Standard vs Knative：谁持有空闲容量
 * ============================================================ */
function deployModes() {
  const UID = 'c5o';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Standard 与 Knative：谁持有空闲容量，决定冷启动与闲置成本', { size: 12.5, color: 'var(--ink-soft)' }));

  // 双栏模式对照（左名右值扫读）
  const rows = [
    ['Scale-to-Zero', '不支持', '原生支持'],
    ['Cold Start', '无冷启动', '有冷启动延迟'],
    ['Autoscaling', 'HPA + 可选 KEDA', 'KPA（按每 pod 并发）'],
    ['Queuing', '不支持', 'activator 排队'],
    ['每 pod 开销', '最小', 'queue-proxy sidecar'],
  ];
  body.push(gradCard(UID, 'warm', 36, 48, 316, 176, '#cbb98d'));
  body.push(cap(52, 70, 'Standard（Raw Deployment）', { size: 11.5, weight: '650' }));
  body.push(gradCard(UID, 'cool', 368, 48, 316, 176, '#aebcd2'));
  body.push(cap(384, 70, 'Knative', { size: 11.5, weight: '650' }));
  rows.forEach(([k, a, b], i) => {
    const y = 92 + i * 26;
    body.push(cap(52, y, k, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(336, y, a, { mono: true, size: 9, anchor: 'end' }));
    body.push(cap(384, y, k, { size: 9, color: 'var(--ink-faint)' }));
    body.push(cap(668, y, b, { mono: true, size: 9, anchor: 'end', color: i < 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 246, '冷启动暴露（式 1，Poisson 间隙近似）：p_cold = e^(−λ·t_grace)，t_grace = 30 s 教学值', { size: 10 }));
  body.push(cap(150, 271, '稀疏 λ=0.01', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(160, 260, 0.741 * 400, 'url(#c5o-seal)', 0));
  body.push(cap(160 + 0.741 * 400 + 8, 271, '74.1% 撞冷启动', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 295, '稠密 λ=1', { mono: true, size: 9, anchor: 'end' }));
  body.push(growBar(160, 284, 3, '#c9c4b8', 0.2));
  body.push(cap(172, 295, '≈0（e⁻³⁰）：几乎不撞', { mono: true, size: 9.5 }));
  body.push(cap(36, 318, '稀疏流量若 t_cold=60 s：每请求平均额外延迟 ≈ 0.741×60 ≈ 44.5 s，对交互式 SLO 是灾难', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 332, 648, '稠密流量本就不需要缩到零 —— LLM 推荐 Standard：常驻 minReplicas ≥ 1，请求直达 pod，无排队无冷启动'));
  body.push(cap(36, 378, 'Knative 的零副本期请求不被拒绝：activator 先缓冲，触发 KPA 把副本从 0 拉到 1，pod 就绪再转发', { size: 9.5 }));
  body.push(cap(36, 396, 'KPA 窗口：60 s stable + 6 s panic，panic 阈值 2× 目标并发；containerConcurrency 是硬上限，超出缓冲等待', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 412, body, { label: 'Standard 与 Knative 部署模式对照：scale-to-zero 冷启动 autoscaling queuing 每 pod 开销五轴；冷启动暴露 p_cold 等于 e 的负 λ 乘 t_grace 次方，稀疏 λ 等于 0.01 时 74.1% 撞冷启动平均额外 44.5 秒，稠密 λ 等于 1 趋零；LLM 推荐 Standard 常驻；Knative activator 缓冲激活，KPA 60 秒 stable 6 秒 panic 2 倍目标并发' }).svg();
}

/* ============================================================
 * 5.1 §6（afterHeading）— canary：weight 比例语义 + 错误预算上界（签名）
 * ============================================================ */
function canarySlo() {
  const UID = 'c5b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'canary 切流量：weight 是比例不是百分比，错误率按流量加权混合', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：weight 语义面板
  body.push(gradCard(UID, 'panel', 36, 48, 268, 168, '#cbb98d'));
  body.push(cap(52, 70, 'weight 语义（比例，非百分比）', { size: 10.5, weight: '650' }));
  const v1 = node({ id: 'v1', x: 52, y: 82, w: 104, h: 38, role: 'data', title: 'v1 weight 9', sub: '旧版', mono: true, titleSize: 10, subSize: 7.5 });
  const v2 = node({ id: 'v2', x: 172, y: 82, w: 104, h: 38, role: 'attn', title: 'v2 weight 1', sub: '新版', mono: true, titleSize: 10, subSize: 7.5 });
  nodes.push(v1, v2); body.push(v1.svg, v2.svg);
  body.push(cap(52, 140, 'w = 1/(9+1) = 0.1，即 90/10', { mono: true, size: 9.5 }));
  body.push(cap(52, 158, '9:9 = 50/50；(90,10) 同给 w=0.1', { size: 9 }));
  body.push(cap(52, 176, '成员对称无 primary/canary，oldest route 胜', { size: 9 }));
  body.push(cap(52, 194, 'group 须同 model name + LoRA adapter set', { size: 9, color: 'var(--ink-faint)' }));

  // 右：e(w) 线性图（w 0..0.15 → x360..660；e 0.001..0.004 → y216..84）
  body.push(cap(340, 62, 'e(w) = (1−w)·e_old + w·e_new（式 2，对 w 线性）', { mono: true, size: 9.5 }));
  body.push(`<line class="dia-edge strong" x1="360" y1="216" x2="660" y2="216"/>`);
  body.push(`<line class="dia-edge" x1="360" y1="216" x2="360" y2="84"/>`);
  [[0, 360], [0.05, 460], [0.1, 560], [0.15, 660]].forEach(([w, x]) => body.push(cap(x, 230, String(w), { mono: true, size: 8, anchor: 'middle' })));
  [['0.1%', 216], ['0.2%', 172], ['0.3%', 128], ['0.4%', 84]].forEach(([t, y]) => body.push(cap(354, y + 3, t, { mono: true, size: 8, anchor: 'end' })));
  body.push(`<path class="dia-edge strong" d="M360 216 L660 90.6"/>`);
  body.push(easePulse('M360 216 L660 90.6', 0.4, 2.2));
  body.push(`<line class="dia-edge dash" x1="360" y1="172" x2="660" y2="172" stroke="var(--seal)"/>`);
  body.push(cap(660, 166, '预算 e_max = 0.2%', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge dash" x1="465.3" y1="172" x2="465.3" y2="216" stroke="var(--seal)"/>`);
  body.push(cap(465, 244, 'w_max≈5.26%', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="560" cy="132.4" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(560, 104, 'e(0.1)=0.29% 撞穿', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(dualCard(UID, 'cool', 36, 262, 316, 52, '#aebcd2', '保住 9:1 的条件', '新版错误率须压到', '≤ 1.1%', '(0.002−0.9×0.001)/0.1'));
  body.push(dualCard(UID, 'warm', 368, 262, 316, 52, '#cbb98d', '命题 1：流量上界', '(预算−旧版)/(新版−旧版)', '≈0.0526', 'canary 最多 5.26% 流量', true));

  body.push(callout(36, 330, 648, 'weight:0 暗部署警告：网关可能不暖后端，之后增 weight 触发 CDS+RDS 同时更新可致瞬断 —— 建议 weight:1 起步暖机'));
  body.push(cap(36, 376, '代入教学构造值：e_old=0.001（0.1%）· e_new=0.02（2% 回归）· e_max=0.002（0.2% 预算）', { size: 9.5 }));
  body.push(cap(36, 394, 'e_new ≤ e_old 时预算不约束 w；e_new=e_old 时式 (3) 分母为零，须用「新版不差」情形而非套公式', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 412, 'attainment 同结构：a(w) = (1−w)·a_old + w·a_new —— 错误率与达标率都是按流量加权的每请求指标', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 430, 'stop=true force-stop：pod 缩 0 释放 GPU、保留资源供 rollback；InferenceService canary 仅 Knative，Standard 自 v0.21 新增', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 446, body, { label: 'canary 错误预算：weight 是比例非百分比，9 比 1 归一化得 w 等于 0.1；错误率按流量加权 e(w) 线性；命题 1 流量上界 w_max 等于预算减旧版除以新版减旧版约 0.0526 即 5.26%；9 比 1 切时 e 等于 0.29% 撞穿 0.2% 预算，保住 9 比 1 须新版错误率不超 1.1%；weight 0 暗部署 CDS 加 RDS 瞬断警告建议 weight 1 起步；attainment 同结构' }).svg();
}

/* ============================================================
 * 5.1 §7（afterHeading）— 权重到节点的四条存储路径
 * ============================================================ */
function storagePaths() {
  const UID = 'c5p';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['green', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '权重到节点的四条路径：把拉取从请求关键路径挪到后台或缓存', { size: 12.5, color: 'var(--ink-soft)' }));

  const paths = [
    ['storageUri + StorageContainer', 'init container 在 pod 启动时拉', '每个新 pod 可能重拉', 'warm', '#cbb98d', 'hf:// / gs:// / s3:// / PVC → 共享 volume'],
    ['Modelcar（OCI provider）', '模型打成 OCI image', '特定 tag → IfNotPresent', 'cool', '#aebcd2', '节点已有该 tag 镜像就免拉；latest 重拉'],
    ['LocalModelCache', 'download job 预拉到节点 NVMe', 'pod 启动直接读本地', 'green', '#a9bfa9', 'cluster 级 + namespace 多租户变体'],
    ['KernelCache（vLLM）', 'compile/CUDA graph 捕获为 OCI', '省冷启动的预热段', 'blue', '#9fb0c6', '4 个 CRD：NodeGroup/Node/Capture/Cache'],
  ];
  paths.forEach(([name, mech, val, g, stroke, sub], i) => {
    const y = 48 + i * 62;
    body.push(dualCard(UID, g, 36, y, 648, 54, stroke, name, sub, val, mech));
  });

  body.push(cap(36, 312, '共同点：把「权重字节到节点」这一步提前或缓存，冷启动分解（5.2 §5）的 t_load 段因此可被压缩', { size: 9.5 }));
  body.push(callout(36, 326, 648, 'LocalModelCache 文档声明：启动 15–20 min → ~1 min（[C] 声明，无详细测量方法；实测数字见 5.2 §5）', { tone: 'ink' }));
  body.push(cap(36, 372, 'ModelMesh 已 archived（2026-04-14，read-only），不作 live 选项；本地缓存改由 LocalModel 系 CRD 承担', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 388, body, { label: 'KServe 权重到节点四条存储路径：storageUri 加 StorageContainer 由 init container 启动时拉、Modelcar OCI 特定 tag IfNotPresent 用节点缓存、LocalModelCache download job 预拉节点 NVMe、KernelCache 把 compile 与 CUDA graph 捕获为 OCI 省预热段；共同点是把拉取移出请求关键路径压缩 t_load；LocalModelCache 声明 15 到 20 分钟降到约 1 分钟无详细测量方法；ModelMesh 已归档' }).svg();
}

/* ============================================================
 * 5.2 §3（afterHeading）— 指标接线：HPA 比例映射 + 采样链滞后
 * ============================================================ */
function metricWiring() {
  const UID = 'c5q';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '指标到副本数：HPA 按比例映射，采样链每一段都引入滞后', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(dualCard(UID, 'warm', 36, 48, 648, 52, '#cbb98d', 'HPA 算法（式 1）', 'n_desired = ceil(n_current × m_current/m_target)', '4×3=12', '当前 4 副本 · 队列均值 30 · 目标 10'));
  body.push(cap(36, 118, '比例落在 tolerance 0.1 死区（如 1.05）则不动作 —— 防抖的第一道闸；多指标各算一个再取最大', { size: 9.5 }));

  // 采样链
  const chain = [
    ['m', 36, '引擎 /metrics', 'vllm:* 指标'],
    ['prom', 190, 'Prometheus', 'scrape 15-30 s'],
    ['rr', 344, 'recording rule', 'P90 预聚合'],
    ['poll', 498, 'autoscaler poll', 'HPA 15 s / KEDA 30 s'],
  ].map(([id, x, title, sub]) => {
    const n = node({ id, x, y: 132, w: 140, h: 46, role: 'proj', title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(684, 158, '→ 副本数', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(36, 198, '每段滞后叠加稳定窗：扩容响应是分钟级而非秒级 —— 冗余 quota 必须先行，信号到时流量已撞 SLO', { size: 9.5, color: 'var(--seal-deep)' }));

  // 指标归属五行
  body.push(cap(36, 226, 'serving 指标接哪类 HPA metric：', { size: 10.5, weight: '650' }));
  const mets = [
    ['queue depth', 'vllm:num_requests_waiting', 'External / Custom'],
    ['running requests', 'vllm:num_requests_running', 'External / Custom'],
    ['KV cache 利用率', 'vllm:gpu_cache_usage_perc', 'External / Custom'],
    ['TTFT / TPOT P90', 'histogram _seconds', 'External（预聚合）'],
    ['CPU / memory', 'metrics-server', 'Resource（不能到零）'],
  ];
  mets.forEach(([name, metric, kind], i) => {
    const y = 238 + i * 30;
    body.push(`<rect x="36" y="${y}" width="648" height="26" rx="6" fill="${i === 4 ? 'url(#c5q-cool)' : 'url(#c5q-panel)'}" stroke="${i === 4 ? '#aebcd2' : '#c6c0af'}" stroke-width="0.8"/>`);
    body.push(cap(52, y + 17, name, { size: 9.5 }));
    body.push(cap(240, y + 17, metric, { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(668, y + 17, kind, { mono: true, size: 8.5, anchor: 'end', color: i === 4 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(cap(36, 406, '两条接线：HPA + prometheus-adapter（桥接 Custom Metrics API），或 KEDA Prometheus scaler 直查（无需 adapter）', { size: 9.5 }));
  body.push(cap(36, 424, '缺指标 pod 保守处理：scale-down 按消耗 100%、scale-up 按 0% 重算均值；CPU 另有 30 s readiness delay 与 5 min 初始化窗', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 442, '新 pod 预热期 CPU 飙高但还没产能，不排除会误判满载继续扩 —— 与 llm-d scale-up credit（§4）是同一问题的两种对策', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 458, body, { label: 'serving 指标接线：HPA 按当前指标除目标指标的比例乘当前副本向上取整，tolerance 0.1 死区防抖多指标取最大；采样链引擎 metrics 经 Prometheus scrape 15 到 30 秒 recording rule 预聚合到 autoscaler poll，响应分钟级；queue depth running KV util TTFT TPOT 走 External Custom，CPU memory 走 Resource 不能到零；HPA 加 adapter 或 KEDA 直查两条接线；缺指标 pod 保守重算与两个初始窗' }).svg();
}

/* ============================================================
 * 5.2 §4（afterHeading）— KEDA 0↔1 / HPA 1↔N + SLO-aware 控制律（签名）
 * ============================================================ */
function kedaHpaWiring() {
  const UID = 'c5c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'KEDA 管 0↔1、HPA 管 1↔N：activation 优先于 scaling', { size: 12.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['m', 36, '引擎 /metrics', 'vllm:* 指标', 'data'],
    ['prom', 170, 'Prometheus', 'scrape 15-30 s', 'proj'],
    ['keda', 304, 'KEDA scaler', '直查 · poll 30 s', 'op'],
    ['hpa', 438, 'KEDA 生成的 HPA', 'autoscaling/v2 · 1↔N', 'attn'],
    ['dep', 572, 'Deployment', 'replicas（多机调 group）', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 48, w: 122, h: 48, role, title, sub, titleSize: 9.5, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }

  // 两个 phase 面板
  body.push(gradCard(UID, 'warm', 36, 116, 316, 108, '#cbb98d'));
  body.push(cap(52, 138, 'Activation phase（0↔1）· KEDA operator', { size: 10.5, weight: '650' }));
  body.push(cap(52, 158, 'IsActive 判定；activationThreshold 默认 0', { size: 9 }));
  body.push(cap(52, 174, '严格大于才激活；minReplicaCount≥1 恒 active', { size: 9 }));
  body.push(cap(52, 190, 'CPU/mem 不能单独到零（须配 external scaler）', { size: 9 }));
  body.push(cap(52, 210, 'v1.37 起 object/external 指标原生可到零（beta 默认开）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'cool', 368, 116, 316, 108, '#aebcd2'));
  body.push(cap(384, 138, 'Scaling phase（1↔N）· 生成的 HPA', { size: 10.5, weight: '650' }));
  body.push(cap(384, 158, '副本 ≥1 后按 threshold 伸缩', { size: 9 }));
  body.push(cap(384, 174, '坑：threshold 10 / activation 50 / 指标 40', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 190, '→ 未过激活阈值缩到零，「even the HPA requires 4」', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 210, '规避：activationThreshold ≤ threshold（或显式 0）', { size: 8.5 }));

  // SLO-aware 控制律数轴
  body.push(cap(36, 248, 'llm-d SLO-aware 控制律：s_raw = max(P90 TTFT/500, P90 TPOT/50)，clamp 2.0 + 45 s 平滑', { size: 9.5 }));
  body.push(`<line class="dia-edge strong" x1="140" y1="282" x2="620" y2="282"/>`);
  body.push(`<rect class="dia-mx-hot" x="332" y="274" width="72" height="16" rx="3"/>`);
  [[0, 140], [0.4, 332], [0.55, 404], [1.0, 620]].forEach(([s, x]) => body.push(cap(x, 298, String(s), { mono: true, size: 8, anchor: 'middle' })));
  body.push(cap(332, 268, '缩阈值 0.40', { size: 8, anchor: 'middle' }));
  body.push(cap(404, 268, '扩阈值 0.55', { size: 8, anchor: 'middle' }));
  body.push(cap(368, 316, '死区 [0.40, 0.55]：信号在区内抖动不动作，防 flap', { size: 8.5, anchor: 'middle' }));
  body.push(`<circle cx="572" cy="282" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(572, 268, '0.9 > 0.55 → 扩', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="356" cy="282" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(356, 332, '0.45 在死区 → 不缩', { size: 8.5, anchor: 'middle' }));
  body.push(easePulse('M140 282 H620', 0.6, 2.4));

  body.push(cap(36, 356, 'scale-up credit c = r/n_inst：provisioned 8 只 4 个 ready → c=0.5，预热期扩容信用减半防过扩', { size: 9.5 }));
  body.push(cap(36, 374, 'llm-d HPA behavior：扩 max(100%, 4 pods)/60 s + 30 s stabilization；缩 1 pod/120 s + 180 s window', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 392, '信号四族：in-flight load / queue depth / pool saturation / token backlog（后两者须 flowControl gate 开启）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 406, 648, 'WVA 命名漂移：llm-d 已弃旧 WVA 转 KEDA+EPP；KServe v0.21 llmisvc 仍集成 WVA controller（spec.scaling）'));

  return scene(720, 448, body, { label: 'KEDA 与 HPA 接线：引擎 metrics 经 Prometheus 到 KEDA scaler 直查生成 HPA 调 Deployment 副本；activation phase 管 0 到 1 按 IsActive 严格大于激活阈值，scaling phase 管 1 到 N，activation 优先，指标 40 低于激活阈值 50 即缩到零；v1.37 object external 可到零；llm-d SLO-aware 控制律扩阈值 0.55 缩阈值 0.40 死区防抖，scale-up credit 等于 ready 除 provisioned 等于 0.5 防预热过扩；WVA 命名漂移' }).svg();
}

/* ============================================================
 * 5.2 §5（afterHeading）— scale-to-zero 盈亏平衡：SLO 罚主导（签名）
 * ============================================================ */
function breakEven() {
  const UID = 'c5d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '缩到零值不值：盈亏平衡间隙 I* = t_cold + P/(u_P·n)，SLO 罚主导', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 54, 'I* 三档（u_P=2 · n=1 · t_cold=60 s）：灰=冷启动，朱砂=SLO 罚', { size: 9.5 }));
  const rows = [
    ['P=0', 68, [[60, 'soft']], 'I*=60 s：空闲比冷启动长就值', false],
    ['P=0.01', 100, [[60, 'soft'], [18, 'seal']], 'I*=78 s：罚抬 18 s', false],
    ['P=1.0', 132, [[60, 'soft'], [1800, 'seal']], 'I*=1860 s ≈ 31 min', true],
  ];
  rows.forEach(([lab, y, segs, note, hot], ri) => {
    body.push(cap(140, y + 15, lab, { mono: true, size: 9.5, anchor: 'end' }));
    let x = 150;
    segs.forEach(([w, tone], si) => {
      const pw = Math.max(6, w * 0.07);
      body.push(growBar(x, y, pw, tone === 'seal' ? 'url(#c5d-seal)' : '#c9c4b8', ri * 0.2 + si * 0.1, 20));
      x += pw + 3;
    });
    body.push(cap(x + 6, y + 15, note, { size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(150, 168, 'P=1：1800/1860=96.8% 来自 SLO 罚；小段加宽，值已标注', { size: 9, color: 'var(--seal-deep)' }));

  // per-cycle 对比面板
  body.push(gradCard(UID, 'panel', 400, 48, 284, 116, '#cbb98d'));
  body.push(cap(416, 70, 'per-cycle 成本对比（Ī=300 s）', { size: 10, weight: '650' }));
  body.push(cap(416, 90, '常驻：u_P·n·Ī = 0.1667 USD', { mono: true, size: 9 }));
  body.push(cap(416, 106, '缩零：loading 0.0333 + 罚 0.01 = 0.0433', { mono: true, size: 9 }));
  body.push(cap(416, 122, '每 cycle 净省 0.1233 USD', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(416, 142, 'loading 期 GPU 已分配要付费，不是免费省闲置', { size: 8.5 }));
  body.push(cap(416, 156, 'Ī > I* 才值得缩到零', { size: 8.5 }));

  body.push(cap(36, 192, '频率形式（式 3）：Δ = f·u_P·n·(Ī − I*) —— 可行对 Ī=300 s · f=6 次/h（教学构造）', { size: 9.5 }));
  const f1 = node({ id: 'f1', x: 36, y: 204, w: 316, h: 50, role: 'norm', title: 'Δ = 6×(2/3600)×222 ≈ 0.74 USD/h', sub: 'I_tot = f·Ī = 1800 s = H/2（半时 idle，可行）', mono: true, titleSize: 10.5, subSize: 8 });
  const f2 = node({ id: 'f2', x: 368, y: 204, w: 316, h: 50, role: 'attn', title: '两道守恒：f·Ī ≤ H · Δ ≤ u_P·n·H', sub: '1.0 − 0.26 = 0.74 ≤ 2 USD/h ✓ · f ≤ H/Ī = 12 次/h', mono: true, titleSize: 10.5, subSize: 8 });
  nodes.push(f1, f2); body.push(f1.svg, f2.svg);
  body.push(edge(f1, f2, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(f2.left[0], f2.left[1], 1, 0));
  body.push(callout(36, 268, 648, '坑：Ī=300 配 f=26.67 → 总空闲 8001 s > 3600 s/h、节省 3.29 > 常驻 2 USD/h，两道守恒都违反 —— 先定频率上界'));

  // Poisson f(λ) 曲线
  body.push(cap(36, 314, '冷启动频率非单调（命题 2）：f(λ) = 3600·λ·e^(−λ·t_grace)，峰在 λ = 1/t_grace', { size: 9.5 }));
  body.push(`<line class="dia-edge" x1="140" y1="402" x2="560" y2="402"/>`);
  const curve = 'M140 402 C152 388 162 375 175 365 S220 340 257 340 S300 344 315 346 S455 372 490 377 S545 384 560 386';
  body.push(`<path class="dia-edge strong" d="${curve}"/>`);
  body.push(easePulse(curve, 0.8, 2.6));
  body.push(`<line class="dia-edge dash" x1="257" y1="340" x2="257" y2="402" stroke="var(--seal)"/>`);
  body.push(cap(257, 332, '峰 λ=1/30≈0.0333', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(330, 338, 'f_peak=120e⁻¹≈44.15/h', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(175, 358, '26.67', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(490, 370, '17.92', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(150, 396, '3.49', { mono: true, size: 7.5 }));
  [[0, 140], [0.0333, 257], [0.1, 490]].forEach(([l, x]) => body.push(cap(x, 414, String(l), { mono: true, size: 7.5, anchor: 'middle' })));
  body.push(cap(580, 350, 't_grace=30 s', { mono: true, size: 8.5 }));
  body.push(cap(580, 366, '太稀请求少、', { size: 8.5 }));
  body.push(cap(580, 380, '太稠不缩零，', { size: 8.5 }));
  body.push(cap(580, 394, '中间最频繁', { size: 8.5 }));

  body.push(cap(36, 438, 'P 货币化三来源（教学参数）：SLA 赔偿 / 流失收入 / attainment 下降；交互式 LLM 的 P 重、离线批处理 P≈0', { size: 9.5 }));
  body.push(cap(36, 456, '冗余 quota 与缩到零互斥：缩到零在线容量为 0 —— 高 SLO 要冗余就常驻，低 SLO 可中断才考虑缩零', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 472, body, { label: 'scale-to-zero 盈亏平衡：命题 1 平衡间隙 I 星等于冷启动时间加 SLO 罚除以时价乘 GPU 数；u_P 等于 2 n 等于 1 t_cold 等于 60 秒时 P 等于 0 得 60 秒 P 等于 0.01 得 78 秒 P 等于 1 得 1860 秒其中 96.8% 是罚；频率形式可行对 Ī 300 秒 f 6 次每小时省 0.74 USD 每小时满足两道守恒；冷启动频率 Poisson 非单调峰在 λ 等于 1 除 t_grace 约 44.15 次每小时；冗余 quota 与缩到零互斥' }).svg();
}

/* ============================================================
 * 5.2 §6（afterHeading）— 冷启动四段分解 + 官方数字各自测量条件（签名）
 * ============================================================ */
function coldStartDecomp() {
  const UID = 'c5e';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0'], ['ink', '#3a3f46', '#23272d'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '冷启动四段：调度 + 拉镜像 + 加载权重 + 预热，大头在后两段', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '教学构造（NVMe 3 GB/s · 镜像已缓存）：t_load = W/BW_load（式 6）', { size: 9.5 }));
  const seg8 = [[2, 'soft'], [0.01, 'soft'], [5.3, 'warm'], [20, 'ink']];
  const seg70 = [[2, 'soft'], [0.01, 'soft'], [46.7, 'warm'], [30, 'ink']];
  [[seg8, 64, '8B', '≈27 s（W=16 GB）'], [seg70, 94, '70B', '≈79 s（W=140 GB）']].forEach(([segs, y, lab, note], ri) => {
    body.push(cap(140, y + 13, lab, { mono: true, size: 9.5, anchor: 'end' }));
    let x = 150;
    segs.forEach(([w, tone], si) => {
      const pw = Math.max(2, w * 5.5);
      const fill = tone === 'warm' ? '#cbb98d' : tone === 'ink' ? '#3a3f46' : '#c9c4b8';
      body.push(growBar(x, y, pw, fill, ri * 0.2 + si * 0.08, 18));
      x += pw + 3;
    });
    body.push(cap(x + 6, y + 13, note, { mono: true, size: 8.5 }));
  });
  body.push(cap(150, 128, 'sched 2 · image 0（缓存）· load 5.3/46.7 · warm 20/30 —— §5 用的 60 s 是介于两者之间的教学占位', { size: 8.5 }));
  body.push(`<rect x="150" y="138" width="10" height="8" rx="2" fill="#c9c4b8"/>`);
  body.push(cap(164, 146, 'sched/image', { size: 8 }));
  body.push(`<rect x="230" y="138" width="10" height="8" rx="2" fill="#cbb98d"/>`);
  body.push(cap(244, 146, 'load', { size: 8 }));
  body.push(`<rect x="280" y="138" width="10" height="8" rx="2" fill="#3a3f46"/>`);
  body.push(cap(294, 146, 'warm', { size: 8 }));

  // Pod Snapshot 三段 + 窗口前 image pull
  body.push(gradCard(UID, 'panel', 36, 160, 648, 118, '#cbb98d'));
  body.push(cap(52, 182, 'llm-d GKE Pod Snapshot（Qwen3-32B/H100 · vLLM v0.26.0 · [C] 官方 guide）', { size: 10, weight: '650' }));
  body.push(cap(52, 200, '冷启动 277.4 s（4m37s）= 三段和 277.3 s；image pull 4.0 s 在计时窗口前（四段实和 281.3 s）', { size: 9 }));
  body.push(growBar(52, 214, 6, '#c9c4b8', 0, 20));
  body.push(cap(55, 248, 'image pull 4.0（窗口前）', { size: 8 }));
  body.push(growBar(76, 214, 120, '#cbb98d', 0.15, 20));
  body.push(growBar(199, 214, 208, 'url(#c5e-seal)', 0.3, 20));
  body.push(growBar(410, 214, 116, '#3a3f46', 0.45, 20));
  body.push(cap(136, 210, 'container+import 75.1', { size: 8, anchor: 'middle' }));
  body.push(cap(303, 210, 'download+load 129.8（61.03 GiB）', { size: 8, anchor: 'middle' }));
  body.push(cap(468, 210, 'engine init 72.4', { size: 8, anchor: 'middle' }));
  body.push(cap(540, 226, 'restore 18.0 s', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(growBar(540, 232, 29, 'url(#c5e-seal)', 0.6, 12));
  body.push(cap(576, 242, '= 14.0+4.0 → 15.4×', { mono: true, size: 8.5 }));
  body.push(cap(52, 266, '快照制作另含 sleep 17.4 + checkpoint+upload 33.2（65.73 GiB）一次性开销；「one data point, not a specification」', { size: 8.5 }));

  // 官方数字四行（左名右值）
  body.push(cap(36, 300, '官方披露（各数只在自身测量条件下有效）：', { size: 10.5, weight: '650' }));
  const off = [
    ['KServe LocalModelCache', '节点 NVMe 预拉', '15-20 min → ~1 min', '[C] 声明，无测量方法'],
    ['Dynamo fast-loading', '554 GiB/TP16 · Lustre', '~76 min → ~5 min', '官方 ~14×'],
    ['llm-d ModelExpress P2P', '70.6 GB/worker · H200+IB', 'HBM→HBM 2.7 s', '[B] 环境特定'],
    ['llm-d SLO-aware warmup', 'compile cache + probe', '~2m15s → ~100 s', '[C] guide'],
  ];
  off.forEach(([name, scene_, val, tag], i) => {
    const y = 312 + i * 30;
    body.push(`<rect x="36" y="${y}" width="648" height="26" rx="6" fill="url(#c5e-panel)" stroke="#c6c0af" stroke-width="0.8"/>`);
    body.push(cap(52, y + 17, name, { size: 9.5 }));
    body.push(cap(250, y + 17, scene_, { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(500, y + 17, val, { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
    body.push(cap(668, y + 17, tag, { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 438, 648, '不能横比：五行硬件/模型/并行度/存储路径各不同 —— 15.4× 与 14× 不是「谁更快」，是各自条件下的压缩比'));
  body.push(cap(36, 484, '加载路径差（同一 70.6 GB，[B]）：P2P HBM 2.7 s（~26 GB/s）/ fastsafetensors NFS 11.6 s / default NFS 22.6 s（~3.1）', { size: 9 }));
  body.push(cap(36, 502, 'P2P 比 NFS default 快约 8×（22.6/2.7）；优化冷启动攻 t_load 与 t_warm，不是调度', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 518, body, { label: '冷启动四段分解调度加拉镜像加载权重加预热，教学 8B 约 27 秒 70B 约 79 秒大头加载与预热；llm-d GKE Pod Snapshot 冷启动 277.4 秒等于 container import 75.1 加 download load 129.8 加 engine init 72.4 三段和 277.3，image pull 4.0 秒窗口前，restore 18 秒得 15.4 倍；官方四行 LocalModelCache Dynamo ModelExpress warmup 各自测量条件不能横比；加载路径 P2P 2.7 秒对 NFS 22.6 秒' }).svg();
}

/* ============================================================
 * 5.2 §7（afterHeading）— 多机伸缩单位是 group：LWS + gang
 * ============================================================ */
function lwsGroup() {
  const UID = 'c5r';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '多机伸缩的单位是 group：扩一个副本就建一整个 LWS 组', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '例：70B TP16、每节点 8 GPU → 一个副本 = 2 节点 = size 2（1 leader + 1 worker）；replicas=3 → 6 pod / 48 GPU', { size: 9.5 }));

  // 三个 group（leader + worker 芯片）
  for (let g = 0; g < 3; g++) {
    const x = 36 + g * 220;
    body.push(gradCard(UID, 'panel', x, 68, 204, 74, '#cbb98d'));
    body.push(cap(x + 12, 88, `group ${g}（replica ${g}）`, { size: 9.5, weight: '650' }));
    body.push(`<rect x="${x + 12}" y="98" width="88" height="30" rx="6" fill="url(#c5r-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
    body.push(cap(x + 56, 117, 'leader · 8 GPU', { mono: true, size: 8, anchor: 'middle' }));
    body.push(`<rect x="${x + 106}" y="98" width="86" height="30" rx="6" fill="url(#c5r-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
    body.push(cap(x + 149, 117, 'worker · 8 GPU', { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(36, 160, 'HPA 经 scale 子资源调的是 replicas（group 数），不是 pod 数 —— gang 原子准入，不会出现「半个 TP 组」', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(dualCard(UID, 'cool', 36, 176, 316, 56, '#aebcd2', '为什么 gang 是硬约束', 'TP 组是一个通信域', '缺一张卡', '16 卡 TP16 跑不了 all-reduce', true));
  body.push(dualCard(UID, 'warm', 368, 176, 316, 56, '#cbb98d', '逐 pod 调度的后果', '半个组占着卡却不可用', '既浪费', '又服务不了请求（2.1 同源）'));

  body.push(cap(36, 254, 'LWS 的接线：两层 StatefulSet（leader + 每 leader 一个 worker 组）、gang + exclusive topology、all-or-nothing restart', { size: 9.5 }));
  body.push(cap(36, 272, '稳定身份：headless service per replica + env LWS_LEADER_ADDRESS / LWS_GROUP_SIZE / LWS_WORKER_INDEX（引擎建通信域用）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 286, 648, '分工：同构多机用 LWS；异构 PD 用 DisaggregatedSet + per-role RoleScaler（5.3）—— llm-d 的 PD 分离正建在其上', { tone: 'ink' }));

  return scene(720, 330, body, { label: '多机推理伸缩单位是 group：70B TP16 每节点 8 GPU 一个副本等于 2 节点 size 2，replicas 3 得 6 pod 48 GPU；HPA 经 scale 子资源调 replicas 即 group 数，gang 原子准入不出现半个 TP 组；TP 组是通信域缺一张卡跑不了 all-reduce；LWS 两层 StatefulSet 稳定身份 env；同构多机 LWS 异构 PD DisaggregatedSet 加 RoleScaler' }).svg();
}

/* ============================================================
 * 5.2 §8（afterHeading）— drain 时间线：readiness/preStop 并行 + PDB（签名）
 * ============================================================ */
function drainTimeline() {
  const UID = 'c5f';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'drain 时间线：readiness 摘除与 preStop 并行，endpoint 传播到位在 t≈0+', { size: 12.5, color: 'var(--ink-soft)' }));

  // 主轴 t 0..60 → x60..660（10 px/s），y210
  body.push(`<line class="dia-edge strong" x1="60" y1="210" x2="660" y2="210"/>`);
  [[0, 60, 56, 'end'], [5, 110, 106, 'end'], [60, 660, 664, 'start']].forEach(([t, x, lx, an]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="205" x2="${x}" y2="215"/>`);
    body.push(cap(lx, 202, `t=${t}`, { mono: true, size: 8, anchor: an }));
  });
  // readiness lane（上）
  body.push(`<path class="dia-edge" d="M60 210 V100 H70"/>`);
  body.push(arrowHead(70, 100, 1, 0));
  body.push(easePulse('M60 210 V100 H70', 0, 1.4));
  body.push(cap(60, 88, 'readiness 置 False → EndpointSlice 摘除（异步传播）', { size: 9 }));
  body.push(cap(84, 104, 't≈0+ 传播到位 → 网关停派新请求（与 preStop 并行）', { size: 9, color: 'var(--seal-deep)' }));
  // preStop lane（中）
  body.push(growBar(60, 132, 50, '#c9c4b8', 0, 16));
  body.push(cap(120, 144, 'preStop sleep 5 s —— 等 endpoint 传播完成（必要段，非可选优化）', { size: 9 }));
  // in-flight lane（下）：SIGTERM 后引擎 ms 级迁移剩余 KV，t≈5+ 在途清空/迁走即退出（与正文围栏时序一致；短条为示意宽度）
  body.push(growBar(110, 168, 12, '#cbb98d', 0.2, 16));
  body.push(easePulse('M110 176 H122', 0.5, 1.6));
  body.push(cap(134, 176, '在途请求继续 decode（长尾）→ 引擎 grace：剩余 KV 一次性转发健康实例（8.5 式 6，ms 级）', { size: 9 }));
  body.push(cap(134, 192, 't≈5+ 在途清空/迁走 → 进程退出（迁移 ms 级，条宽为示意）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge" x1="122" y1="184" x2="122" y2="210"/>`);
  // SIGTERM / SIGKILL
  body.push(`<line class="dia-edge strong" x1="110" y1="150" x2="110" y2="210"/>`);
  body.push(cap(110, 232, 't=5 SIGTERM', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="660" y1="150" x2="660" y2="210" stroke="var(--seal)"/>`);
  body.push(cap(660, 232, 't=60 SIGKILL 强杀上限', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(60, 258, 't=0 删除 pod / HPA scale-down 触发 —— readiness 摘除与 preStop 两路并行启动', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'cool', 36, 276, 316, 84, '#aebcd2'));
  body.push(cap(52, 298, 'PDB 只挡 eviction（voluntary）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 316, 'minAvailable/maxUnavailable · best-effort 可违反', { size: 9 }));
  body.push(cap(52, 332, '不挡 HPA scale-down / rolling update（不经 eviction API）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 348, '保最小副本用 minReplicas / 冗余 quota（8.5 已讲）', { size: 9 }));
  body.push(gradCard(UID, 'warm', 368, 276, 316, 84, '#cbb98d'));
  body.push(cap(384, 298, 'terminationGracePeriodSeconds', { size: 10.5, weight: '650' }));
  body.push(cap(384, 316, '默认 30 s · SIGTERM 后等待 · preStop 在 SIGTERM 前', { size: 9 }));
  body.push(cap(384, 332, 'LLM 长输出收尾数十秒，默认 30 s 往往不够须调大', { size: 9 }));
  body.push(cap(384, 348, '须 ≥ 最长在途收尾 + 迁移时间，否则 SIGKILL 丢请求', { size: 9 }));

  body.push(cap(36, 382, '各平台 scale-down：Dynamo 不等 in-flight（min_endpoint 兜底 + --migration-limit 迁移）· AIBrix drain-before-delete', { size: 9 }));
  body.push(cap(36, 400, 'KServe force-stop（stop=true 缩 0 保 rollback）· DeepInfer grace 1 min 转发（8.5 已讲）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 418, '两个时间尺度：引擎 grace 迁移 ms 级，K8S grace window s 级上限 —— 平台给足窗口，引擎窗口内做 ms 级迁移', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 434, body, { label: 'drain 时间线：t 等于 0 删除 pod 触发 readiness 置 False 经 EndpointSlice 摘除与 preStop sleep 5 秒两路并行，endpoint 传播到位在 t 约 0 加网关停派新请求；t 等于 5 SIGTERM 在途继续 decode 并由引擎 grace 毫秒级转发剩余 KV，t 约 5 加进程退出，t 等于 60 SIGKILL 上限；PDB 只挡 eviction 不挡 HPA scale-down，保最小副本用 minReplicas；grace window 须大于最长在途收尾' }).svg();
}

/* ============================================================
 * 5.2 §9（afterHeading）— Dynamo planner 双模的 K8S 落地
 * ============================================================ */
function plannerDual() {
  const UID = 'c5s';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Dynamo planner 双模落地：慢模设下界防低估，快模做修正防突发', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(dualCard(UID, 'warm', 36, 48, 316, 64, '#cbb98d', 'throughput-based（慢模）', '流量预测 + 引擎性能模型', '180 s 周期', '算「保 SLA 至少几副本」的下界'));
  body.push(dualCard(UID, 'cool', 368, 48, 316, 64, '#aebcd2', 'load-based（快模）', 'FPM 事件流在线回归', '5 s 周期', '反应式修正实测延迟'));
  body.push(cap(36, 130, '前馈 + 反馈的组合：单一周期无法同时兼顾趋势与突发（与 §4 llm-d recording rule 15 s + hysteresis 同一思想）', { size: 9.5 }));

  const chain = [
    ['pl', 36, 'planner', '更新 desired worker counts'],
    ['op', 268, 'operator reconcile', 'watch → 增删 Pod'],
    ['dgd', 500, 'DGD 调副本', 'nvidia.com/v1beta1（5.3）'],
  ].map(([id, x, title, sub]) => {
    const n = node({ id, x, y: 146, w: 184, h: 48, role: 'proj', title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(chain[0], chain[1], { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(chain[1].left[0], chain[1].left[1], 1, 0));
  body.push(edge(chain[1], chain[2], { nodes, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'b' }));
  body.push(arrowHead(chain[2].left[0], chain[2].left[1], 1, 0));

  body.push(dualCard(UID, 'blue', 36, 214, 316, 52, '#9fb0c6', 'max_gpu_budget = 8', 'planner 建议再高也不超', '硬上限', '接 2.2 配额准入'));
  body.push(dualCard(UID, 'blue', 368, 214, 316, 52, '#9fb0c6', 'min_endpoint = 1', 'scale-down 兜底', '硬下限', '保证有健康落点（§8）'));

  body.push(callout(36, 282, 648, 'scale-down 时 worker 终止不等 in-flight 请求 —— SLO 保护交给请求迁移（--migration-limit）+ 冗余落点，而非 grace 等待'));
  body.push(cap(36, 328, 'advisory mode 只输出建议不真正 reconcile（供人工审核/仿真）；enforced 才下发 operator', { size: 9.5 }));
  body.push(cap(36, 346, 'load_predictor 四选 arima/prophet/kalman/constant：constant 即不预测（退化为纯反应式），预测误差直接进副本下界', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 364, 'PlannerConfig 其余：optimization_target throughput/latency/load/sla · ttft_ms 500 / itl_ms 50 · connector K8S vs 虚拟', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 380, body, { label: 'Dynamo planner 双模 K8S 落地：throughput 慢模 180 秒周期用流量预测加引擎性能模型算副本下界，load 快模 5 秒周期用 FPM 事件流在线回归修正；planner 更新 desired counts 经 operator reconcile 到 DGD 调副本；max_gpu_budget 8 硬上限 min_endpoint 1 硬下限；scale-down 不等 in-flight 靠请求迁移与冗余落点；advisory 只建议 enforced 才下发；load_predictor 四选' }).svg();
}

/* ============================================================
 * 5.3 §2（afterHeading）— PD 四形态对照（签名）
 * ============================================================ */
function pdFourForms() {
  const UID = 'c5g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'PD 分离四形态：同一原理，四套 CRD 补 Deployment 缺的三件事', { size: 12.5, color: 'var(--ink-soft)' }));

  const lanes = [
    ['LWS DisaggregatedSet', 'disaggregatedset.x-k8s.io/v1', '每 role 一个子 LWS', 'role 名 + label 选', 'proj', '#aebcd2',
      ['RoleScaler /scale per-role（KEP-849）', 'ratio-preserving lockstep rollout', 'KV 由上层（llm-d）接 NIXL'], false],
    ['llm-d v1.0', '单 InferencePool + DisaggregatedSet', 'llm-d.ai/role 标签', '+ decode routing sidecar', 'data', '#c6c0af',
      ['per-role replicas / patch-prefill/decode', 'NIXL TCP 5600 side-channel', 'SGLang bootstrap 8998'], false],
    ['Dynamo DGD', 'nvidia.com/v1beta1', 'ComponentType 严格 enum', 'prefill/decode 一等值', 'attn', '#cf9d92',
      ['独立 replicas + planner 自动', 'NIXL VRAM→VRAM · 多机 Grove/LWS', 'subComponentType 是 v1alpha1 旧写法'], true],
    ['AIBrix StormService', '→RoleSet→PodSet 三层', 'Replica / Pooled Mode', '+ standard pod overflow', 'cache', '#cbb98d',
      ['Pooled role 独立伸缩 = 设计意图', 'autoscaling 未落地（Issue #1260）', 'LMCache / NIXL（kvRole 生产/消费）'], true],
  ];
  lanes.forEach(([p, psub, f, fsub, role, stroke, notes, hot], i) => {
    const y = 50 + i * 88;
    body.push(gradCard(UID, 'panel', 36, y - 6, 648, 80, '#c6c0af'));
    const a = node({ id: `p${i}`, x: 48, y, w: 140, h: 68, role, title: p, sub: psub, titleSize: 9.5, subSize: 6.8 });
    const b = node({ id: `f${i}`, x: 200, y, w: 230, h: 68, role: 'plain', title: f, sub: fsub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(a, b); body.push(a.svg, b.svg);
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    notes.forEach((t, j) => body.push(cap(448, y + 18 + j * 18, t, { size: 8.5, color: hot && j === (i === 2 ? 2 : 1) ? 'var(--seal-deep)' : 'var(--ink-soft)' })));
  });

  body.push(cap(36, 420, '共同底座 LWS：组级滚动 + all-or-nothing restart；DisaggregatedSet 是其上多 role 编排层（KEP-766，v0.11.1 引入）', { size: 9.5 }));
  body.push(callout(36, 434, 648, '选型先定底座（要不要 lockstep/RoleScaler），再定编排（路由/planner/KV）；部署形态与引擎选型正交，底下仍 vLLM/SGLang/TRT-LLM'));
  body.push(cap(36, 480, 'GIE InferencePool（GA）+ LWS/DisaggregatedSet 正在成为事实标准底座；KServe spec.prefill 建在 llm-d 层之上（5.1）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 496, body, { label: 'PD 分离四种 K8S 部署形态对照：LWS DisaggregatedSet 每 role 一个子 LWS 配 RoleScaler 与 ratio-preserving lockstep；llm-d 单 InferencePool 加 role 标签加 decode routing sidecar，NIXL TCP 5600；Dynamo DGD ComponentType 严格 enum，subComponentType 是 v1alpha1 旧写法；AIBrix StormService 三层，Pooled role 独立伸缩是设计意图 autoscaling 未落地 Issue 1260；共同底座 LWS，选型先底座后编排，与引擎正交' }).svg();
}

/* ============================================================
 * 5.3 §2（block 0）— DisaggregatedSet：role → 子 LWS + lockstep
 * ============================================================ */
function disaggregatedSet() {
  const UID = 'c5h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'DisaggregatedSet：每个 role 一个子 LWS，升级锁比例、伸缩按 role', { size: 12.5, color: 'var(--ink-soft)' }));

  const ds = node({ id: 'ds', x: 220, y: 48, w: 280, h: 52, role: 'proj', title: 'DisaggregatedSet', sub: 'spec.roles=[prefill,decode] · slices=1', mono: true, titleSize: 12, subSize: 8 });
  nodes.push(ds); body.push(ds.svg);
  body.push(cap(360, 132, 'orchestrates（label 选，勿硬编码名）', { size: 9, anchor: 'middle' }));

  body.push(gradCard(UID, 'panel', 36, 138, 316, 122, '#cbb98d'));
  body.push(cap(52, 158, '子 LWS <ds>-<slice>-<rev>-prefill', { mono: true, size: 9 }));
  body.push(gradCard(UID, 'panel', 368, 138, 316, 122, '#aebcd2'));
  body.push(cap(384, 158, '子 LWS <ds>-<slice>-<rev>-decode', { mono: true, size: 9 }));
  [['leader', 52], ['worker', 140], ['worker', 228]].forEach(([t, x]) => {
    body.push(`<rect x="${x}" y="170" width="80" height="34" rx="6" fill="url(#c5h-rose)" stroke="#cf9d92" stroke-width="0.9"/>`);
    body.push(cap(x + 40, 191, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  [['leader', 384], ['worker', 472], ['worker', 560]].forEach(([t, x]) => {
    body.push(`<rect x="${x}" y="170" width="80" height="34" rx="6" fill="url(#c5h-green)" stroke="#a9bfa9" stroke-width="0.9"/>`);
    body.push(cap(x + 40, 191, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(52, 224, 'leader + workers（a_P）· TP=1', { size: 9 }));
  body.push(cap(52, 244, 'RoleScaler /scale（prefill）← HPA/KEDA', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 224, 'leader + workers（a_D）· TP=4', { size: 9 }));
  body.push(cap(384, 244, 'RoleScaler /scale（decode）← HPA/KEDA', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(edge(ds, [194, 138], { nodes, portFrom: ds.bottom, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'p' }));
  body.push(arrowHead(194, 138, 0, 1));
  body.push(edge(ds, [526, 138], { nodes, portFrom: ds.bottom, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(arrowHead(526, 138, 0, 1));
  // KV 交接 NIXL（prefill → decode）
  body.push(`<path class="dia-edge strong" d="M308 187 H380" stroke="var(--seal)"/>`);
  body.push(arrowHead(380, 187, 1, 0));
  body.push(easePulse('M308 187 H380', 0.8, 0.9));
  body.push(cap(344, 178, 'KV 交接', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  const lock = node({ id: 'lock', x: 36, y: 278, w: 648, h: 48, role: 'norm', title: 'lockstep rollout：P:D 比例锁定 + 版本同步推进（revision-aware）', sub: 'rolloutStrategy 默认 maxSurge 0 / maxUnavailable 1 · 2-10 role · KV 交接 prefill ─NIXL─► decode（§5）', titleSize: 11, subSize: 8 });
  nodes.push(lock); body.push(lock.svg);
  body.push(edge([194, 260], lock, { nodes, portTo: [250, 278], pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'lp' }));
  body.push(arrowHead(250, 278, 0, 1));
  body.push(edge([526, 260], lock, { nodes, portTo: [470, 278], pulse: true, dur: 1.0, delay: 1.5, uid: UID, eid: 'ld' }));
  body.push(arrowHead(470, 278, 0, 1));

  body.push(cap(36, 346, '补三件事：① lockstep 升级期配比不漂、版本同步（防 KV 布局/协议不兼容）', { size: 9.5 }));
  body.push(cap(36, 364, '② per-role RoleScaler /scale（scaling.mode=External 时自动建）—— xPyD 运行态调节接口（§4.3）', { size: 9.5 }));
  body.push(cap(36, 382, '③ slices 复制拓扑 + subRoles（KEP-960，Ordinal/Hash）做 routing pool 分区；scaling during rollout KEP-1022', { size: 9.5 }));
  body.push(callout(36, 396, 648, '需 LWS controller v0.11.1+ 且 enableDisaggregatedSet=true（v1.0.0 是 LWS 的 GA 版，不是 DisaggregatedSet 引入版）'));
  body.push(cap(36, 442, '为什么 lockstep：P 升新版 D 仍旧版 → KV 布局/传输协议可能不兼容；配比漂移 → 一池过载另一池闲置（§4）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 458, body, { label: 'DisaggregatedSet KEP-766 编排多个子 LWS 每 role 一个，子 LWS 命名 ds-slice-rev-role 用 label 选；prefill 子 LWS leader 加 workers TP1，decode TP4，各配 RoleScaler scale 子资源供 HPA KEDA target；lockstep rollout 锁定 P D 比例并版本同步推进默认 maxSurge 0 maxUnavailable 1；KV 交接 prefill 经 NIXL 到 decode；需 LWS v0.11.1 加 enableDisaggregatedSet' }).svg();
}

/* ============================================================
 * 5.3 §3（block 1）— Dynamo 三通信平面 + KV 数据面 NIXL（签名）
 * ============================================================ */
function dynamoThreePlanes() {
  const UID = 'c5i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'Dynamo 三通信平面：发现 / 请求 / 事件各走一条通道，KV 数据面另走 NIXL', { size: 12.5, color: 'var(--ink-soft)' }));

  const op = node({ id: 'op', x: 36, y: 48, w: 200, h: 48, role: 'op', title: 'Dynamo Operator', sub: 'watch DGD → reconcile DCD/Pod', titleSize: 10.5, subSize: 7.5 });
  nodes.push(op); body.push(op.svg);
  body.push(cap(150, 112, '创建 <name>-frontend ClusterIP Service:8000 入口', { size: 8.5 }));
  const fe = node({ id: 'fe', x: 36, y: 180, w: 150, h: 70, role: 'proj', title: 'Frontend', sub: '(router) · Service:8000', titleSize: 12, subSize: 8 });
  const pf = node({ id: 'pf', x: 460, y: 120, w: 220, h: 56, role: 'attn', title: 'prefill worker', sub: 'ComponentType=prefill（v1beta1 严格 enum）', titleSize: 11, subSize: 7.5 });
  const dc = node({ id: 'dc', x: 460, y: 280, w: 220, h: 56, role: 'norm', title: 'decode worker', sub: 'ComponentType=decode', titleSize: 11, subSize: 7.5 });
  nodes.push(fe, pf, dc); body.push(fe.svg, pf.svg, dc.svg);
  body.push(edge(op, fe, { nodes, portFrom: op.bottom, portTo: fe.top, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'o' }));
  body.push(arrowHead(fe.top[0], fe.top[1], 0, 1));

  // discovery（worker → frontend，虚线）
  body.push(`<path class="dia-edge dash" d="M460 140 C360 120 280 150 186 190"/>`);
  body.push(arrowHead(186, 190, -1, 0.3));
  body.push(easePulse('M460 140 C360 120 280 150 186 190', 0, 1.8));
  body.push(cap(320, 126, 'discovery：DynamoWorkerMetadata + EndpointSlice', { size: 8.5, anchor: 'middle' }));
  // request（frontend → workers，实线）
  body.push(`<path class="dia-edge strong" d="M186 212 C300 212 340 148 460 148"/>`);
  body.push(`<path class="dia-edge strong" d="M186 212 C300 212 340 308 460 308"/>`);
  body.push(arrowHead(460, 148, 1, 0));
  body.push(arrowHead(460, 308, 1, 0));
  body.push(easePulse('M186 212 C300 212 340 148 460 148', 0.4, 1.4));
  body.push(easePulse('M186 212 C300 212 340 308 460 308', 0.7, 1.4));
  body.push(cap(320, 212, 'request plane：tcp（默认）/nats', { size: 8.5, anchor: 'middle' }));
  // event（两 worker 均 emit → frontend，虚线；prefill 边走 request 下曲线与 decode event 之间的空档）
  body.push(`<path class="dia-edge dash" d="M460 165 C390 215 300 240 186 232"/>`);
  body.push(arrowHead(186, 232, -1, -0.07));
  body.push(easePulse('M460 165 C390 215 300 240 186 232', 1.05, 1.8));
  body.push(`<path class="dia-edge dash" d="M460 320 C340 345 270 295 186 246"/>`);
  body.push(arrowHead(186, 246, -1, -0.5));
  body.push(easePulse('M460 320 C340 345 270 295 186 246', 0.9, 1.8));
  body.push(cap(320, 352, 'event plane：zmq（默认）/nats · KV events/FPM（两 worker 均 emit）', { size: 8.5, anchor: 'middle' }));
  // KV 数据面 NIXL（prefill → decode，竖直，不经三平面）
  body.push(`<path class="dia-edge strong" d="M570 176 V280" stroke="var(--seal)"/>`);
  body.push(arrowHead(570, 280, 0, 1));
  body.push(easePulse('M570 176 V280', 1.2, 1.2));
  body.push(cap(580, 222, 'KV 数据面：NIXL', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(580, 236, 'VRAM→VRAM 直传', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(580, 250, '（不经三平面，§5）', { size: 8.5 }));

  body.push(cap(36, 372, '分离动机：discovery 小字节控制面 / request 请求热路径 / event 高频遥测 —— 诉求不同，混一条通道互相干扰', { size: 9.5 }));
  body.push(cap(36, 390, 'K8S 后端用原生 API 对象做发现（免额外 etcd）；bare-metal 才用 etcd（lease 剔 stale）；env DYN_DISCOVERY_BACKEND=kubernetes', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(callout(36, 404, 648, 'ComponentType v1beta1 严格 enum（prefill/decode 一等值）；subComponentType 是 v1alpha1 旧写法，docs overview 页示例滞后'));
  body.push(cap(36, 450, '多机组件（nodeCount>1）须 Grove+KAI（默认）或 LWS+Volcano，无则 operator 硬报错；rank 别名 DYNAMO_RANK/DYNAMO_LEADER_ADDRESS', { size: 9.5 }));
  body.push(cap(36, 468, 'planner 更新 desired counts → operator reconcile 增删 Pod；scale-down 不等 in-flight（min_endpoint 兜底，5.2 §9）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 484, body, { label: 'Dynamo 三通信平面：Operator watch DGD reconcile 创建 frontend ClusterIP Service 8000；discovery 平面 worker 经 DynamoWorkerMetadata 加 EndpointSlice 注册到 frontend，request 平面 tcp 默认 nats 转发请求到 prefill decode worker，event 平面 zmq 默认 nats 回传 KV events 与 FPM；KV 数据面走 NIXL VRAM 到 VRAM 直传不经三平面；ComponentType v1beta1 严格 enum；多机须 Grove 加 KAI 或 LWS 加 Volcano 否则硬报错' }).svg();
}

/* ============================================================
 * 5.3 §4（afterHeading）— 部署格点 + KV 带宽需求（签名）
 * ============================================================ */
function deployLattice() {
  const UID = 'c5j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '部署格点：实例粒度把连续配比取整到格点，粒度越大浪费越多', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'x* = ceil(R/h_P) · y* = ceil(R/h_D) · n_GPU* = x*·a_P + y*·a_D ≥ R/G*（G* = g_P·g_D/(g_P+g_D)，8.2 式 3）', { mono: true, size: 9 }));

  body.push(gradCard(UID, 'panel', 36, 68, 316, 100, '#cbb98d'));
  body.push(cap(52, 88, 'a_P=a_D=1（单卡实例 · R=10 rps）', { size: 9.5, weight: '650' }));
  [['P', 52, 'rose'], ['P', 124, 'rose'], ['D', 196, 'green']].forEach(([t, x, g]) => {
    body.push(`<rect x="${x}" y="98" width="64" height="30" rx="6" fill="url(#c5j-${g})" stroke="${g === 'rose' ? '#cf9d92' : '#a9bfa9'}" stroke-width="0.9"/>`);
    body.push(cap(x + 32, 117, t, { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(cap(52, 146, 'x*=ceil(10/5.6)=2 · y*=ceil(10/10)=1', { mono: true, size: 8.5 }));
  body.push(cap(52, 160, 'n_GPU*=3 · G_dep=3.33 · 下界 2.79 → 损失 7%', { size: 8.5 }));
  body.push(gradCard(UID, 'rose', 368, 68, 316, 100, '#cf9d92'));
  body.push(cap(384, 88, 'a_P=a_D=4（TP=4 实例 · 同 R=10）', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  [['P（TP=4）', 384, 'rose'], ['D（TP=4）', 536, 'green']].forEach(([t, x, g]) => {
    body.push(`<rect x="${x}" y="98" width="136" height="30" rx="6" fill="url(#c5j-${g})" stroke="${g === 'rose' ? '#cf9d92' : '#a9bfa9'}" stroke-width="0.9"/>`);
    body.push(cap(x + 68, 117, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(384, 146, 'x*=ceil(10/22.4)=1 · y*=ceil(10/40)=1', { mono: true, size: 8.5 }));
  body.push(cap(384, 160, 'n_GPU*=8 · R_sys=22.4 · G_dep=2.8 → 损失 22%', { size: 8.5, color: 'var(--seal-deep)' }));

  const g1 = node({ id: 'g1', x: 36, y: 184, w: 316, h: 48, role: 'norm', title: '连续下界仍 2.79 GPU', sub: 'a=1 部署 3 GPU（取整 +7%）', mono: true, titleSize: 11, subSize: 8 });
  const g2 = node({ id: 'g2', x: 368, y: 184, w: 316, h: 48, role: 'attn', title: 'provisioning 开销 2.87×', sub: 'a=4 部署 8 GPU —— 格点稀疏离平衡线远', mono: true, titleSize: 11, subSize: 8 });
  nodes.push(g1, g2); body.push(g1.svg, g2.svg);
  body.push(edge(g1, g2, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'g' }));
  body.push(arrowHead(g2.left[0], g2.left[1], 1, 0));
  body.push(cap(36, 252, '说明：假设 g_P/g_D 不随实例并行度变（隔离取整效应）；实际 TP=4 通信折损须 profiling（8.1），此处只演示粒度→取整', { size: 9 }));

  body.push(cap(36, 276, 'KV 聚合 egress 需求（式 1）：BW_KV = λ·κL·T_in —— 8B 设定 κL=131072 B/token · T_in=4096 · λ=10', { size: 9.5 }));
  const k1 = node({ id: 'k1', x: 36, y: 290, w: 200, h: 48, role: 'data', title: '每请求 KV 0.537 GB', sub: '聚合 5.37 GB/s = 42.9 Gbps', mono: true, titleSize: 10, subSize: 7.5 });
  const k2 = node({ id: 'k2', x: 252, y: 290, w: 200, h: 48, role: 'proj', title: 'n_P=2 → 每 P-GPU 2.68', sub: 'GB/s < BW* 4.05（未持续饱和）', mono: true, titleSize: 10, subSize: 7.5 });
  const k3 = node({ id: 'k3', x: 468, y: 290, w: 216, h: 48, role: 'norm', title: 'RDMA 50 GB/s 够', sub: 'TCP 0.2 GB/s 不够（聚合 5.37）', mono: true, titleSize: 10, subSize: 7.5 });
  nodes.push(k1, k2, k3); body.push(k1.svg, k2.svg, k3.svg);
  body.push(edge(k1, k2, { nodes, pulse: true, dur: 1.1, delay: 0.8, uid: UID, eid: 'k1' }));
  body.push(arrowHead(k2.left[0], k2.left[1], 1, 0));
  body.push(edge(k2, k3, { nodes, pulse: true, dur: 1.1, delay: 1.1, uid: UID, eid: 'k2' }));
  body.push(arrowHead(k3.left[0], k3.left[1], 1, 0));
  body.push(callout(36, 352, 648, '式 (1) 是到达率驱动的实际聚合 egress（随 λ）；BW* 是算力饱和完全隐藏的 per-GPU 峰值 —— 仅 P 池持续饱和时两者才相等'));

  body.push(cap(36, 398, 'xPyD 运行态调节四接口：RoleScaler /scale · Dynamo runtime register/deregister + planner · llm-d per-role patch', { size: 9 }));
  body.push(cap(36, 416, 'AIBrix Pooled role 独立伸缩是设计意图，autoscaling 未落地（Issue #1260，spec.replicas>1 被拒）—— 现只能手动调 replicas', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 434, '独立伸缩须配 ratio 约束或外部控制器：配比偏离平衡线 R_sys=min(n_P·g_P, n_D·g_D) 受短板限制，长板池闲置（8.2 命题 2）', { size: 9 }));
  body.push(cap(36, 452, 'llm-d 官方 xPyD 示例：gpt-oss-120b 5k ISL/250 OSL → 8 个 TP=1 prefill + 2 个 TP=4 decode（16 GPU）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 468, body, { label: 'PD 部署格点命题 1：整数实例 ceil sizing 给最小 GPU 部署，单卡实例 a 等于 1 时 R 等于 10 需 2 prefill 加 1 decode 共 3 GPU，连续下界 2.79 取整损失 7%；TP4 实例 a 等于 4 需 1 加 1 共 8 GPU，provisioning 开销 2.87 倍损失 22%；KV 聚合 egress 需求 BW_KV 等于 λ 乘 κL 乘 T_in 得 5.37 GB/s 即 42.9 Gbps，每 P-GPU 2.68 小于 BW 星 4.05 未持续饱和；AIBrix Pooled autoscaling 未落地 Issue 1260' }).svg();
}

/* ============================================================
 * 5.3 §5（afterHeading）— RDMA vs TCP fallback：TTFT 两个数量级（签名）
 * ============================================================ */
function rdmaTcpTtft() {
  const UID = 'c5k';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'RDMA 还是 TCP：三层配置缺任一，KV 静默退回 TCP，TTFT 差两个数量级', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'panel', 36, 48, 300, 196, '#cbb98d'));
  body.push(cap(52, 68, '三层配置（任一缺失 → 静默 fallback）', { size: 9.5, weight: '650' }));
  const layers = [
    ['l0', 80, 'RDMA 设备暴露', 'rdma/ib · SR-IOV VF · DRA dranet-rdma', 'proj'],
    ['l1', 132, 'GDR 可行性', 'peermem/BAR1/IOMMU/GPU-NIC 同 root', 'cache'],
    ['l2', 184, '传输后端选择', 'UCX_TLS / NIXL（IB/RoCE/UCCL/EFA）', 'op'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 52, y, w: 268, h: 44, role, title, sub, titleSize: 9.5, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 2; i++) {
    body.push(edge(layers[i], layers[i + 1], { nodes, portFrom: layers[i].bottom, portTo: layers[i + 1].top, pulse: true, dur: 0.9, delay: i * 0.4, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(layers[i + 1].top[0], layers[i + 1].top[1], 0, 1));
  }

  body.push(cap(360, 62, '教学带宽计算（8B 设定 T=32768 · KV 4.295 GB）', { size: 9.5 }));
  body.push(cap(360, 88, 'RDMA GDR 50 GB/s', { size: 9 }));
  body.push(growBar(500, 78, 3, 'url(#c5k-seal)', 0, 16));
  body.push(cap(510, 90, 't_xfer = 85.9 ms', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(360, 120, 'TCP fallback 0.2 GB/s（教学）', { size: 9 }));
  body.push(growBar(500, 110, 180, '#c9c4b8', 0.2, 16));
  body.push(cap(500, 142, 't_xfer = 21.5 s → 比值 250×', { mono: true, size: 9 }));
  const disc = node({ id: 'disc', x: 360, y: 156, w: 324, h: 56, role: 'attn', title: '官方披露（Dynamo install docs，[C]）', sub: 'RDMA TTFT ~200–500 ms vs TCP ~98 s（196–490×）', titleSize: 10.5, subSize: 8 });
  nodes.push(disc); body.push(disc.svg);
  body.push(cap(360, 232, '机制：GDR 让 NIC 直访 HBM 免 host bounce；TCP 走内核协议栈 + host 中转，', { size: 9 }));
  body.push(cap(360, 246, '有效带宽可低至 0.1 GB/s 级 —— 带宽差两数量级折成 TTFT 差两数量级', { size: 9 }));

  body.push(callout(36, 272, 648, '坑：「Pod 起来、请求能路由」≠「KV 走 RDMA」—— device plugin 没装 / GDR 没配对时功能正常但 TTFT 暴涨、SLO 全违约'));
  body.push(cap(36, 318, '规避：部署后核 KV 路径（UCX_TLS/NIXL backend 日志 + 带宽实测）；rdma/ib 资源请求与 GDR 前提进部署 checklist', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 336, 'NVLink 不能跨 Pod 边界 —— 跨机 KV 只能 RDMA/TCP；NIXL side-channel TCP 5600 / SGLang bootstrap 8998 是控制面小字节，无妨', { size: 9.5 }));
  body.push(cap(36, 354, '多机 PD 拓扑放置：P/D 对尽量同拓扑域（Kueue TAS / Volcano network-topology plugin / LWS exclusive topology，2.3）', { size: 9.5 }));
  body.push(cap(36, 372, '跨 rail 多跳降有效带宽（gpu 10.1）；GKE DRANET RoCE 支持 hairpin + cross-rail；gang 底座同时承载拓扑约束', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 390, '披露 98 s 对应更大 KV/更慢 TCP 的特定场景，不反推精确几何只引量级；教学 250× 与披露 ~200–500× 同量级', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 406, body, { label: 'RDMA 对 TCP fallback 的 TTFT 两个数量级差：KV 走 RDMA GDR 须三层配置 RDMA 设备暴露 rdma ib SR-IOV DRA、GDR 可行性 peermem BAR1 IOMMU 同 root、传输后端 UCX_TLS NIXL，任一缺失静默 fallback TCP；教学 8B KV 4.295 GB 在 RDMA 50 GB/s 下 85.9 毫秒，TCP 0.2 GB/s 下 21.5 秒比值 250 倍；官方披露 RDMA 200 到 500 毫秒对 TCP 约 98 秒即 196 到 490 倍；NVLink 不跨 Pod，控制面 TCP 无妨数据面必须 RDMA' }).svg();
}

/* ============================================================
 * 5.3 §6（afterHeading）— 两池协同变更与请求级容错 + 选型
 * ============================================================ */
function pdOps() {
  const UID = 'c5t';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '两池协同变更与请求级容错：四平台各给一套机制', { size: 12.5, color: 'var(--ink-soft)' }));

  const ops = [
    ['升级期配比保持', 'ratio-preserving lockstep + revision-aware routing', 'DisaggregatedSet / llm-d', 'green', '#a9bfa9'],
    ['缩容不丢请求', 'drain-before-delete（draining 标签 + timeout）', 'AIBrix', 'warm', '#cbb98d'],
    ['scale-down 杀 in-flight', 'worker 终止不等 in-flight，min_endpoint 兜底', 'Dynamo planner', 'rose', '#cf9d92'],
    ['请求级容错', '--migration-limit N 迁移 in-flight；sidecar 引擎死自动重启', 'Dynamo', 'cool', '#aebcd2'],
    ['整组重启', 'all-or-nothing + maxGroupRestarts / restartBackoff', 'LWS / DisaggregatedSet', 'panel', '#c6c0af'],
  ];
  ops.forEach(([name, mech, plat, g, stroke], i) => {
    const y = 48 + i * 52;
    body.push(dualCard(UID, g, 36, y, 648, 44, stroke, name, mech, plat, ''));
  });

  body.push(cap(36, 322, '选型（可判定）：', { size: 10.5, weight: '650' }));
  const pick = [
    ['要 K8S SIG 标准底座 + lockstep/RoleScaler', 'LWS DisaggregatedSet + llm-d'],
    ['多引擎混合 fleet + SLA planner + 请求迁移', 'Dynamo operator'],
    ['ByteDance 栈 + KV offloading + gateway plugins', 'AIBrix StormService'],
    ['多机 TP/PP 组件', '必装 Grove+KAI 或 LWS+Volcano'],
    ['跨机 KV 低 TTFT', 'RDMA device plugin + GDR 配对'],
  ];
  pick.forEach(([scene_, choice], i) => {
    const y = 334 + i * 26;
    body.push(cap(52, y + 12, scene_, { size: 9 }));
    body.push(cap(668, y + 12, choice, { mono: true, size: 9, anchor: 'end', color: 'var(--ink-soft)' }));
    body.push(`<line class="dia-edge" x1="36" y1="${y + 20}" x2="684" y2="${y + 20}"/>`);
  });

  body.push(callout(36, 474, 648, '部署形态选型与引擎选型正交：编排层底座定好后，底下引擎仍按 inference 8.4 选 vLLM/SGLang/TRT-LLM，两层不混'));

  return scene(720, 516, body, { label: 'PD 分离运维四平台机制对照：升级期配比保持 lockstep 加 revision-aware routing 归 DisaggregatedSet 与 llm-d，缩容不丢请求 drain-before-delete 归 AIBrix，scale-down 杀 in-flight 靠 min_endpoint 兜底归 Dynamo planner，请求级容错 migration-limit 迁移归 Dynamo，整组重启 all-or-nothing 归 LWS；选型五行标准底座选 DisaggregatedSet 加 llm-d、多引擎 planner 选 Dynamo、ByteDance 栈选 AIBrix、多机必装 gang 底座、跨机低 TTFT 须 RDMA 加 GDR；部署形态与引擎选型正交' }).svg();
}

/* ============================================================
 * 5.4 §2（afterHeading）— production-stack 三件：router/helm/LMCache
 * ============================================================ */
function prodStack() {
  const UID = 'c5u';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'production-stack 三件：router 路由、helm 部署、LMCache 共享 KV', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '官方定位：「vLLM’s reference system for K8S-native cluster-wide deployment」· 版本锚 vllm-stack-0.1.14', { size: 9.5 }));

  body.push(gradCard(UID, 'warm', 36, 68, 648, 92, '#cbb98d'));
  body.push(cap(52, 90, 'router：六种 routingLogic', { size: 11, weight: '650' }));
  body.push(cap(52, 108, 'roundrobin（默认）/ session / prefixaware / kvaware / disaggregated_prefill / …_orchestrated', { mono: true, size: 8.5 }));
  body.push(cap(52, 128, 'PrefixAware：HashTrie 最长前缀匹配，假设无 prefix cache eviction；阈值下回退 least-inflight；chunk 128 字符', { size: 9 }));
  body.push(cap(52, 146, 'Kvaware：经 LMCache controller（pull/reply/heartbeat）查 KV 位置，HashRing 选实例；阈值默认 2000', { size: 9, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 36, 172, 316, 92, '#aebcd2'));
  body.push(cap(52, 194, 'helm：modelSpec 是模型服务单元', { size: 11, weight: '650' }));
  body.push(cap(52, 212, 'name/repository/tag/modelURL/replicaCount/', { mono: true, size: 8 }));
  body.push(cap(52, 226, 'requestCPU/Memory/GPU/pvcStorage/vllmConfig', { mono: true, size: 8 }));
  body.push(cap(52, 246, '多模型 = 多个 modelSpec；operator CRD 含 LoraAdapter', { size: 9 }));
  body.push(gradCard(UID, 'blue', 368, 172, 316, 92, '#9fb0c6'));
  body.push(cap(384, 194, 'LMCache 集成两条用况', { size: 11, weight: '650' }));
  body.push(cap(384, 212, 'sharing-kv-cache：remote KV 跨实例共享', { size: 9 }));
  body.push(cap(384, 228, 'disaggregated-prefill：kvRole producer/consumer', { size: 9 }));
  body.push(cap(384, 246, '+ nixlRole sender/receiver · nixlPeerPort 55555', { mono: true, size: 8 }));

  body.push(cap(36, 286, 'GIE 集成示例用 agentgateway + llm-d-router EPP（kgateway 2.2 已不支持 inference-extension，迁移注）', { size: 9.5 }));
  body.push(cap(36, 304, 'KEDA autoscaling（chart v0.1.11+）集成 kube-prometheus-stack 子 chart，Prometheus scaler 直查（伸缩接线在 5.2）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 320, body, { label: 'production-stack 三件：router 六种 routingLogic，PrefixAware HashTrie 最长前缀匹配假设无 eviction chunk 128 字符，Kvaware 经 LMCache controller 查 KV 位置 HashRing 选实例阈值 2000；helm modelSpec 是模型服务单元多模型即多个 modelSpec，operator CRD 含 LoraAdapter；LMCache sharing-kv-cache 跨实例共享与 disaggregated-prefill producer consumer nixlPeerPort 55555；GIE 集成 agentgateway 加 llm-d-router EPP；KEDA chart 直查 Prometheus' }).svg();
}

/* ============================================================
 * 5.4 §3（afterHeading）— AIBrix 三块：KV offload / 两路径 / gateway plugins
 * ============================================================ */
function aibrixStack() {
  const UID = 'c5v';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'AIBrix 三块：KV 分层 offload、两条分布式推理路径、gateway plugins', { size: 12.5, color: 'var(--ink-soft)' }));

  // KV offload 两层
  body.push(gradCard(UID, 'panel', 36, 48, 648, 96, '#cbb98d'));
  body.push(cap(52, 70, 'KV cache offloading framework（v0.3.0 起）', { size: 10.5, weight: '650' }));
  const l1 = node({ id: 'l1', x: 52, y: 82, w: 200, h: 44, role: 'cache', title: 'L1 DRAM（默认）', sub: 'Offloading Connector + CUDA kernels', titleSize: 10, subSize: 7 });
  const l2 = node({ id: 'l2', x: 300, y: 82, w: 240, h: 44, role: 'proj', title: 'L2 distributed', sub: 'InfiniStore / HPKV / Vineyard · 跨引擎复用', titleSize: 10, subSize: 7 });
  nodes.push(l1, l2); body.push(l1.svg, l2.svg);
  body.push(edge(l1, l2, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'kv' }));
  body.push(arrowHead(l2.left[0], l2.left[1], 1, 0));
  body.push(cap(560, 100, 'KVCache CRD 编排', { size: 9 }));
  body.push(cap(560, 114, '分布式 cache cluster', { size: 9 }));
  body.push(cap(560, 128, '（watcher 记 Redis membership）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(dualCard(UID, 'cool', 36, 156, 316, 56, '#aebcd2', '路径一：KubeRay', 'RayClusterFleet / ReplicaSet', 'mirror', 'Deployment 语义'));
  body.push(dualCard(UID, 'warm', 368, 156, 316, 56, '#cbb98d', '路径二：native', 'StormService · PodSet', '无 KubeRay', '三层与 Mode 见 5.3 §2'));

  body.push(gradCard(UID, 'green', 36, 224, 648, 76, '#a9bfa9'));
  body.push(cap(52, 246, 'gateway plugins（数据面 Envoy Gateway + ext_proc）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 264, 'router 本地高频 pod metrics cache（热路径不阻塞 live query）；gateway 副本经 Redis 共享 rate-limit counter + 可选 prefix index', { size: 9 }));
  body.push(cap(52, 282, 'AI Engine Runtime sidecar（webhook 注入）：metrics / 下载权重 / LoRA load-unload / ModelClaim sleep-wake —— 不代理推理流量', { size: 9, color: 'var(--ink-faint)' }));

  body.push(cap(36, 322, 'pluggable eviction（LRU / S3FIFO）；Connector interface：mput_mget / prefetch / rdma / gdr_put / gdr_get', { size: 9.5 }));
  body.push(cap(36, 340, '学术对照 MemServe（arXiv:2406.17565，[B]）：elastic memory pool + global prompt tree locality-aware 路由 —— 机制参照，非生产选项', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 356, body, { label: 'AIBrix 三块：KV cache offloading 两层 L1 DRAM 默认 Connector 加 CUDA kernels 与 L2 distributed InfiniStore HPKV Vineyard 跨引擎复用，KVCache CRD 编排分布式 cache cluster watcher 记 Redis membership；分布式推理两路径 KubeRay RayClusterFleet mirror Deployment 语义与 native StormService PodSet 无 KubeRay；gateway plugins 数据面 Envoy ext_proc 本地 metrics cache 加 Redis 共享 rate-limit counter，sidecar 做 metrics 下载权重 LoRA load-unload 不代理推理流量；MemServe 学术对照非生产选项' }).svg();
}

/* ============================================================
 * 5.4 §4（afterHeading）— adapter 热加载与 affinity 路由 + 模型注册
 * ============================================================ */
function loraOrchestration() {
  const UID = 'c5w';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'adapter 热加载与路由：声明式 CRD + 节点侧执行器 + affinity 路由', { size: 12.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['crd', 36, 'LoraAdapter / ModelAdapter', 'production-stack / AIBrix CRD'],
    ['exec', 268, 'operator / sidecar', '节点侧执行 load-unload'],
    ['eng', 500, '引擎 API', 'add_lora / pin_lora / list_loras'],
  ].map(([id, x, title, sub]) => {
    const n = node({ id, x, y: 48, w: 184, h: 48, role: 'proj', title, sub, titleSize: 10, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(chain[0], chain[1], { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(chain[1].left[0], chain[1].left[1], 1, 0));
  body.push(edge(chain[1], chain[2], { nodes, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'b' }));
  body.push(arrowHead(chain[2].left[0], chain[2].left[1], 1, 0));

  body.push(gradCard(UID, 'panel', 36, 112, 648, 84, '#cbb98d'));
  body.push(cap(52, 134, '路由取舍：请求带 adapter 标识', { size: 10.5, weight: '650' }));
  body.push(cap(52, 152, '纯 affinity（送已驻留 Pod）：热点 adapter 的请求全压到少数 Pod', { size: 9 }));
  body.push(cap(52, 168, '纯负载均衡（送轻载 Pod）：频繁冷加载，从主存/远端换入 adapter 的延迟进 TTFT', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 186, 'lora-affinity-scorer 把亲和作为 scoring 一项而非硬约束（6.2）—— 正是这个取舍的平台实现', { size: 9 }));

  body.push(callout(36, 210, 648, 'prefix cache 按 adapter 分区：不同 adapter 即使 prompt 逐字相同也不共享前缀块 —— 命中率须按 adapter 分组算，否则系统性偏高'));
  body.push(cap(36, 256, '驻留集合按热度规划：热 adapter 钉住（pin_lora）、冷 adapter 留主存；n_hot 上限由显存计算定（与 KV 池互斥）', { size: 9.5 }));

  body.push(cap(36, 284, '模型注册与版本管理：', { size: 10.5, weight: '650' }));
  const reg = [
    ['modelSpec（name/repository/tag/modelURL）', 'production-stack · tag 定版本'],
    ['TrainedModel / InferenceGraph', 'KServe · 注册 / ensemble'],
    ['ModelClaim（exp，v0.8）', 'AIBrix · 模型与 Pod 解耦，idle sleep 释显存、请求来 wake'],
    ['ModelWarmup（exp）', 'AIBrix · node-pinned Job 预拉 image/artifact'],
    ['InferenceModelRewrite（llm-d.ai/v1alpha2）', 'llm-d · model name rewrite → 流量切分 / canary'],
  ];
  reg.forEach(([name, role_], i) => {
    const y = 296 + i * 26;
    body.push(cap(52, y + 12, name, { mono: true, size: 8.5 }));
    body.push(cap(668, y + 12, role_, { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(`<line class="dia-edge" x1="36" y1="${y + 20}" x2="684" y2="${y + 20}"/>`);
  });
  body.push(cap(36, 442, 'ModelMesh 已 archived（2026-04-14），不作推荐；版本灰度经 InferenceModelRewrite 做 canary（5.1）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 458, body, { label: 'adapter 热加载集群接口：LoraAdapter 与 ModelAdapter CRD 经 operator 或 sidecar 节点侧执行 load-unload 到引擎 add_lora pin_lora；路由取舍纯 affinity 热点压少数 Pod 纯负载均衡频繁冷加载延迟进 TTFT，lora-affinity-scorer 把亲和作 scoring 一项；prefix cache 按 adapter 分区命中率须分组算；驻留集合热钉住冷留主存；模型注册 modelSpec TrainedModel ModelClaim sleep wake ModelWarmup InferenceModelRewrite canary；ModelMesh 已归档' }).svg();
}

/* ============================================================
 * 5.4 §5（block 0）— 多模型放置：全副本 vs 共享基座 + LoRA（签名）
 * ============================================================ */
function sharedBase() {
  const UID = 'c5l';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['rose', '#f8ebe6', '#f1d8cf'], ['green', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '多模型放置（n_model=100 · 8B 设定）：100 份 base 对 1 份 base + 100 个 adapter', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'rose', 36, 48, 648, 96, '#cf9d92'));
  body.push(cap(52, 68, '全模型副本 M_full = n_model × W_base', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  [['GPU0', 52], ['GPU1', 156], ['GPU2', 260], ['GPU98', 408], ['GPU99', 512]].forEach(([t, x]) => {
    body.push(`<rect x="${x}" y="78" width="96" height="34" rx="6" fill="url(#c5l-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
    body.push(cap(x + 48, 92, t, { mono: true, size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 48, 105, 'base 16.1 GB', { mono: true, size: 7, anchor: 'middle' }));
  });
  body.push(cap(372, 100, '……', { size: 14, anchor: 'middle' }));
  body.push(cap(624, 100, '×100', { mono: true, size: 9 }));
  body.push(cap(52, 132, '100 份 base = 1610 GB 常驻（每模型独立一份权重）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'green', 36, 158, 648, 122, '#a9bfa9'));
  body.push(cap(52, 178, '共享基座 + LoRA M_share = W_base + n_model × W_adp', { size: 10.5, weight: '650' }));
  const gpu0 = node({ id: 'gpu0', x: 52, y: 190, w: 200, h: 50, role: 'norm', title: 'GPU0：base 16.1 GB', sub: '+ 热 adapter × n_hot（SGMV）', titleSize: 10.5, subSize: 8 });
  nodes.push(gpu0); body.push(gpu0.svg);
  body.push(cap(280, 192, 'adapter 池（主存常驻 · LRU 按需换入 · pin_lora 钉住）', { size: 9 }));
  [['adp0', 280], ['adp1', 368], ['adp2', 456], ['adp99', 568]].forEach(([t, x]) => {
    body.push(`<rect x="${x}" y="200" width="80" height="30" rx="6" fill="url(#c5l-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
    body.push(cap(x + 40, 213, t, { mono: true, size: 8, anchor: 'middle' }));
    body.push(cap(x + 40, 225, '90.2 MB', { mono: true, size: 7, anchor: 'middle' }));
  });
  body.push(cap(544, 218, '…', { size: 12, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M252 215 H280"/>`);
  body.push(easePulse('M252 215 H280', 0.4, 0.9));
  body.push(cap(52, 262, '1 份 base + 100 adapter = 25.1 GB（全驻留）= 全副本的 1.56%', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 276, '请求路由：model name → 共享 base；adapter 标识 → 已驻留 Pod（affinity，§4）', { size: 8.5 }));

  body.push(cap(36, 302, '命题 1（式 1）：M_share/M_full = 1/n_model + W_adp/W_base = 0.01 + 0.0056 = 0.0156 → 节省 98.4%', { size: 9.5 }));
  body.push(`<rect x="36" y="314" width="600" height="16" rx="3" fill="#c9c4b8"/>`);
  body.push(growBar(36, 314, 9.4, 'url(#c5l-seal)', 0, 16));
  body.push(cap(644, 326, '1.56%', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 348, 'n_model=10 → 10.56% · n_model=1000 → 0.66% · 节省天花板 1 − W_adp/W_base = 99.44%', { mono: true, size: 9 }));

  body.push(cap(36, 372, '成本计算（教学 c_GPU=2 USD/GPU-h · 730 h/月）：权重常驻 100 GPU → 1 GPU，146000 → 1460 USD/月', { size: 9.5 }));
  body.push(callout(36, 386, 648, '边界反例：不同基座无法共享（式 1 不适用）；全模型微调 W_adp→W_base 比值→1/n_model+1，节省消失 —— 前提是同 base + 低秩增量'));
  body.push(cap(36, 432, '说明：权重常驻显存计算，忽略 KV/激活；实际 GPU 数还受吞吐容量约束（按 SLO 配副本，9.1）', { size: 9.5 }));
  body.push(cap(36, 450, 'n_hot=1000 → 90.2 GB 超 H100 80 GB：大 n_model 必然主存常驻 + LRU 换入；prefix cache 按 adapter 分区（extra keys 含 lora）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 468, '集群接口：LoraAdapter CRD（production-stack）/ ModelAdapter CRD + sidecar load-unload（AIBrix）/ ModelClaim sleep-wake', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 484, body, { label: '多模型放置全副本对共享基座加 LoRA：n_model 等于 100 时全副本每模型独立一份 base 16.1 GB 共 1610 GB 常驻；共享基座一份 base 加热 adapter 池主存常驻 LRU 按需换入，1 份 base 加 100 adapter 等于 25.1 GB 为全副本 1.56%；命题 1 显存比等于 1 除 n_model 加 W_adp 除 W_base 节省 98.4% 天花板 99.44%；成本权重常驻 100 GPU 降到 1 GPU 146000 降到 1460 USD 每月；前提同 base 加低秩增量' }).svg();
}

/* ============================================================
 * 5.4 §6（afterHeading）— 存储带宽：t_load=W/BW_eff，官方 ~14×（签名）
 * ============================================================ */
function storageBw() {
  const UID = 'c5m';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['blue', '#e9edf2', '#d9e1ea'], ['seal', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '加载带宽：t_load = W/BW_eff，存储编排的全部设计就是抬这个瓶颈', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'Dynamo fast-model-loading 披露反推（554 GiB/TP16 · W = 554×2³⁰ = 5.949×10¹¹ B，[C]）', { size: 9.5 }));
  body.push(cap(150, 81, 'default loader', { size: 9, anchor: 'end' }));
  body.push(growBar(160, 70, 274, '#c9c4b8', 0, 16));
  body.push(cap(442, 82, '~76 min（4560 s）→ BW_eff ≈ 130 MB/s', { mono: true, size: 9 }));
  body.push(cap(150, 111, 'streamer+Lustre', { size: 9, anchor: 'end' }));
  body.push(growBar(160, 100, 18, 'url(#c5m-seal)', 0.2, 16));
  body.push(cap(186, 112, '~5 min（300 s）→ BW_eff ≈ 2.0 GB/s', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(160, 132, '提升官方 ~14×（逐字「~76 min to ~5 min (~14×)」；精确 4575/318 = 14.4×；76/5 = 15.2 是整数除法派生比、非披露倍数）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(160, 148, 'default 反推 ~130 MB/s 与披露 ~124 MB/s 同量级；fast ~2.0 GB/s 与披露 stripe1 读 ~2.0 GB/s 同量级', { size: 8.5 }));

  const routes = [
    ['r0', 36, '缓存命中路线', 'LocalModelCache NVMe 预拉 / Modelcar IfNotPresent', 'norm'],
    ['r1', 252, '抬远端带宽路线', 'runai_streamer 并行拉 + Lustre striping 多 OST', 'proj'],
    ['r2', 468, 'P2P 直传路线', 'ModelExpress seed 下载 + receiver HBM pull', 'cache'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 168, w: 200, h: 62, role, title, sub, titleSize: 10.5, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  // 三条是并列备选路线（按场景选或并用），不是流水线先后 —— 去链间箭头，卡间加「或」
  body.push(cap(36, 162, '三条备选路线（按场景选，不是流水线先后）：', { size: 9.5, weight: '650' }));
  body.push(cap(244, 203, '或', { size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(460, 203, '或', { size: 9.5, anchor: 'middle', color: 'var(--ink-soft)' }));
  body.push(cap(36, 250, '共同结构：把权重从远端慢存储提前搬到近端快存储（node NVMe/邻居 HBM），加载走快路径 —— 三条路线抬的都是 BW_eff', { size: 9 }));

  body.push(cap(36, 274, 'I/O 块大小与 stripe 旋钮（dd 读）：128 KiB ~228 MB/s · 1 MiB ~854 MB/s · 16 MiB ~1.6 GB/s；stripe1 ~2.0 vs stripe4 ~6.4 GB/s', { size: 9 }));
  body.push(cap(36, 292, '块越大、stripe 越多有效带宽越高；stripe4 ~6.4 GB/s 估 ~1.5 min，实际 ~5 min 含 streamer 并行度/网络/H2D 开销', { size: 9 }));

  body.push(cap(36, 316, '缓存容量规划：node NVMe 装不下全部模型 —— 热模型常驻节点缓存（命中走快路径），冷模型按需远端拉（striping 抬带宽）', { size: 9.5 }));
  body.push(cap(36, 334, '命中率与加载带宽是同一件事两面：命中率高 → 多数走本地 NVMe；低 → 多数走远端须 streamer/striping', { size: 9.5 }));
  body.push(callout(36, 348, 648, '多模型集群三者并用：共享 base 走本地缓存（一份权重多 adapter 复用 §5）· 大模型增量走 striping · 弹性扩容走 P2P', { tone: 'ink' }));
  body.push(cap(36, 394, '说明：本节只算加载一段的有效带宽，不是端到端冷启动（调度/镜像/初始化/预热分解在 5.2）；两章同源不重推', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 410, body, { label: '模型加载带宽 t_load 等于 W 除 BW_eff，BW_eff 取存储路径各跳瓶颈；Dynamo fast-model-loading 554 GiB 即 5.949 乘 10 的 11 次方字节，default loader 约 76 分反推约 130 MB/s，runai_streamer 加 Lustre striping 约 5 分反推约 2.0 GB/s，官方披露约 14 倍精确 4575 除 318 等于 14.4 倍，76 除 5 等于 15.2 是整数除法派生比非披露倍数；存储编排三条并列备选路线缓存命中抬远端带宽 P2P HBM 直传按场景选或并用都抬 BW_eff；块大小与 stripe 旋钮；热冷缓存规划三者并用' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 3\. /,
    title: '双轨 CRD：LLMISVC（v1alpha2）声明 router 自动建 Gateway+HTTPRoute+InferencePool+EPP',
    svg: dualTrackCrd,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 4\. /,
    title: '内置 generative runtime 仅 vLLM 系：SGLang 须自定义；多节点 Ray 与 LWS 两路径不通用',
    svg: runtimeBoundary,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 5\. /,
    title: 'Standard vs Knative：谁持有空闲容量；稀疏流量 74.1% 撞冷启动（式 1）',
    svg: deployModes,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 6\. /,
    title: 'canary 错误预算：weight 是比例非百分比，w_max≈5.26%（9:1 撞穿 0.2% 预算）',
    svg: canarySlo,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 7\. /,
    title: '权重到节点四条路径：把拉取从请求关键路径挪到后台或缓存',
    svg: storagePaths,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 3\. /,
    title: '指标接线：HPA 比例映射 + tolerance 死区；采样链每段滞后 → 分钟级响应',
    svg: metricWiring,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 4\. /,
    title: 'KEDA 0↔1 / HPA 1↔N：activation 优先 + SLO-aware 控制律（阈值 0.55/0.40 · credit c=r/n_inst）',
    svg: kedaHpaWiring,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 5\. /,
    title: 'scale-to-zero 盈亏平衡：I*=t_cold+P/(u_P·n)，SLO 罚主导（P=1→1860 s · Δ=0.74 USD/h）',
    svg: breakEven,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 6\. /,
    title: '冷启动四段分解：Pod Snapshot 三段 277.3 s（image pull 4.0 窗口前）· 官方数字各自测量条件',
    svg: coldStartDecomp,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 7\. /,
    title: '多机伸缩单位是 group：LWS scale 调 replicas，gang 保组完整（70B TP16 → 6 pod/48 GPU）',
    svg: lwsGroup,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 8\. /,
    title: 'drain 时间线：readiness/preStop 并行（endpoint t≈0+）· PDB 只挡 eviction 不挡 scale-down',
    svg: drainTimeline,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 9\. /,
    title: 'Dynamo planner 双模落地：180 s 慢模设下界 + 5 s 快模修正；budget 8 / min_endpoint 1',
    svg: plannerDual,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    afterHeading: /^## 2\. /,
    title: 'PD 四形态对照：DisaggregatedSet / llm-d 单池+role / Dynamo DGD enum / AIBrix StormService',
    svg: pdFourForms,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    replacesBlock: 0,
    title: 'DisaggregatedSet（KEP-766）：role→子 LWS + RoleScaler /scale + 升级锁比例',
    svg: disaggregatedSet,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    replacesBlock: 1,
    title: 'Dynamo 三平面：discovery/request/event 分离，KV 数据面 NIXL 直传不经三平面',
    svg: dynamoThreePlanes,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    afterHeading: /^## 4\. /,
    title: '部署格点：a=1→3 GPU（损失 7%）vs a=4→8 GPU（2.87×）· BW_KV=5.37 GB/s=42.9 Gbps',
    svg: deployLattice,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    afterHeading: /^## 5\. /,
    title: 'RDMA vs TCP fallback：TTFT ~200–500×（教学 85.9 ms vs 21.5 s）· 三层配置缺任一静默退化',
    svg: rdmaTcpTtft,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    afterHeading: /^## 6\. /,
    title: '两池协同变更与请求级容错：lockstep / drain / 迁移 / 整组重启四机制 + 选型五行',
    svg: pdOps,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    afterHeading: /^## 2\. /,
    title: 'production-stack 三件：router 六 routingLogic / helm modelSpec / LMCache 共享 KV',
    svg: prodStack,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    afterHeading: /^## 3\. /,
    title: 'AIBrix 三块：KV 两层 offload + KVCache CRD / KubeRay vs StormService / gateway plugins',
    svg: aibrixStack,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    afterHeading: /^## 4\. /,
    title: 'adapter 热加载与 affinity 路由：CRD + sidecar 执行器；prefix cache 按 adapter 分区',
    svg: loraOrchestration,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    replacesBlock: 0,
    title: '多模型共享基座：M_share/M_full=1/n_model+W_adp/W_base，n_model=100→1.56%（节省 98.4%）',
    svg: sharedBase,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    afterHeading: /^## 6\. /,
    title: '存储带宽：554 GiB 76→5 min 反推 130 MB/s→2.0 GB/s（官方 ~14×，15.2 为派生比）',
    svg: storageBw,
  },
];