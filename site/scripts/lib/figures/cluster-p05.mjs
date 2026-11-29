// cluster P5（05-serving-platform）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p03.mjs（纸面手稿 + 朱砂印章红）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W3 章 fix 闭环后产图）：caption 与章正文同步——
// Dynamo fast-loading 官方 ~14×（76/5=15.2 是整数除法派生比、非披露倍数；精确 4575/318=14.4×）/
// Pod Snapshot 三段 75.1+129.8+72.4=277.3 s（名义 277.4/4m37s），image pull 4.0 s 窗口前独立段（四段实和 281.3）/
// break-even 频率可行对 Ī=300 s · f=6 次/h → Δ=0.74 USD/h（f·Ī≤H 与 Δ≤u_P·n·H 两道守恒）/
// Dynamo v1beta1 ComponentType 严格 enum（subComponentType 是 v1alpha1 workaround，docs overview 页滞后）/
// AIBrix Pooled role 独立伸缩 = 设计意图，autoscaling 未落地（Issue #1260，spec.replicas>1 被拒）/
// HPAScaleToZero v1.37 beta 默认开（object/external 可到零、resource 不可）/
// drain endpoint 传播 t≈0+ 与 preStop 并行（非 sleep 之后）/ bytes 口径 GB/s=10⁹ B/s、κL=131072 B/token（5.3）。
// census（无语言围栏 0 计）：5.3 block0 DisaggregatedSet / block1 Dynamo 三平面；5.4 block0 多模型放置。
//   5.1/5.2/5.4 的 yaml 与 5.1/5.2 的 ```text 围栏带语言 → 管线逐字保留（非 census 块），签名图走 afterHeading。
// 签名插入：5.1 §3 双轨 CRD / §6 canary SLO；5.2 §4 KEDA-HPA / §5 break-even / §6 冷启动 / §8 drain；
//           5.3 §2 四形态 / §4 格点 / §5 RDMA-TCP；5.4 §6 存储带宽。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（L 形/回环/折线通道用 path 直写；渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

/* ============================================================
 * 5.1 §3（afterHeading）— 双轨 CRD：LLMISVC 自动建网关链路（签名）
 * ============================================================ */
function dualTrackCrd() {
  const UID = 'c5a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '双轨 CRD：LLMInferenceService（v1alpha2）建在 llm-d 上，router 声明自动建网关链路', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 250, h: 104, label: 'InferenceService v1beta1' }));
  [['predictor', 50, 66], ['transformer', 122, 74], ['explainer', 202, 66]].forEach(([t, x, w]) => {
    body.push(`<g class="dia-node dia-node-data"><rect x="${x}" y="76" width="${w}" height="26" rx="6"/></g>`);
    body.push(cap(x + w / 2, 93, t, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(52, 118, 'predictive 轨 · LLM 仅基础单节点 · 多节点 Ray', { size: 8 }));
  body.push(cap(52, 134, '无智能路由/PD 分离 · SGLang 须自定义 runtime', { size: 8 }));

  const llm = node({ id: 'llm', x: 340, y: 48, w: 344, h: 52, role: 'proj', title: 'LLMInferenceService（LLM 主线轨）', sub: 'serving.kserve.io/v1alpha2 · spec.router 声明', titleSize: 12, subSize: 8 });
  nodes.push(llm); body.push(llm.svg);

  body.push(cap(36, 160, 'controller 自动创建', { size: 9 }));
  const fan = [
    ['gw', 36, 'Gateway', 'Gateway API 入口', 'proj'],
    ['rt', 200, 'HTTPRoute', '加权 backendRef → 各版本池（§6）', 'data'],
    ['pool', 364, 'InferencePool', 'inference.networking.k8s.io/v1', 'attn'],
    ['epp', 528, 'EPP / Scheduler', 'ext-proc 挂 Gateway（6.1/6.2）', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 176, w: 150, h: 56, role, title, sub, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  fan.forEach((n, i) => {
    body.push(edge(llm, n, { nodes, portFrom: [512, 100], portTo: n.top, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
  });
  body.push(cap(36, 252, 'InferencePool selector 选引擎 pod（llm-d.ai/role 标签，5.3）；canary 每版本一个 InferencePool', { size: 8.5 }));

  body.push(zone({ x: 36, y: 264, w: 648, h: 92, label: '引擎 workload（spec 字段触发）' }));
  const wl = [
    ['dep', 52, 'Deployment 单节点', 'spec.template', 'data'],
    ['lws', 264, 'LeaderWorkerSet 多节点', 'spec.worker 触发 · 5.2/5.3', 'cache'],
    ['pd', 480, 'PD 分离 prefill+decode 池', 'spec.prefill · 5.3', 'attn'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 294, w: 196, h: 46, role, title, sub, titleSize: 10, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(fan[2], wl[1], { nodes, portFrom: [439, 232], portTo: wl[1].top, pulse: true, dur: 1.1, delay: 1.3, uid: UID, eid: 'sel' }));
  body.push(arrowHead(wl[1].top[0], wl[1].top[1], 0, 1));

  body.push(cap(36, 376, '双轨不是新旧替代而是 workload 分流：predictive 模型仍走 InferenceService；多 GPU/高吞吐/PD 分离的 LLM → LLMInferenceService', { size: 9.5 }));
  body.push(cap(36, 394, '内置 generative runtime 仅 vLLM 系；SGLang 须自定义 ServingRuntime，或经 llm-d/Dynamo/AIBrix（引擎中立平台）', { size: 9.5 }));
  body.push(cap(36, 412, 'P5→P6 主 seam：serving CRD 声明 workload，InferencePool/EPP 由同一 CRD 自动落地，无需手工拼装（6.1/6.2 详展）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 430, 'InferencePool v1 GA since GIE v1.0.0（2025-09-09），替代 Service 作 Gateway backend；EPP 经 Envoy ext-proc 选端点', { size: 9.5 }));
  body.push(cap(36, 448, 'LLMISVC 多节点 = LWS；InferenceService 多节点 = Ray（仅 Standard/无 autoscaling/RWX/仅 nccl）—— 两条路径不通用', { size: 9.5 }));
  body.push(cap(36, 466, '依赖前置：Gateway API + GIE（InferencePool + EPP extensionRef）+ LWS；缺这些 CRD/controller 调谐不出完整链路', { size: 9.5 }));

  return scene(720, 482, body, { label: 'KServe 双轨 CRD：InferenceService v1beta1 走 predictive 轨 predictor transformer explainer，LLM 仅基础单节点；LLMInferenceService v1alpha2 建在 llm-d 上，controller watch-reconcile 自动创建 Gateway HTTPRoute InferencePool EPP 四子资源，引擎 workload 由 spec.template Deployment、spec.worker LeaderWorkerSet、spec.prefill PD 池触发；依赖 Gateway API 加 GIE 加 LWS' }).svg();
}

/* ============================================================
 * 5.1 §6（afterHeading）— canary SLO 线性账：w_max=5.26%（签名）
 * ============================================================ */
function canarySlo() {
  const UID = 'c5b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'canary SLO 账是线性混合：weight 是比例非百分比 —— 9:1 → w=0.1，e(0.1)=0.29% 撞穿 0.2% 预算', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 260, h: 180, label: 'weight 语义（比例，非百分比）' }));
  const v1 = node({ id: 'v1', x: 52, y: 76, w: 100, h: 40, role: 'data', title: 'v1 weight 9', sub: '旧版', mono: true, titleSize: 10, subSize: 7.5 });
  const v2 = node({ id: 'v2', x: 168, y: 76, w: 100, h: 40, role: 'attn', title: 'v2 weight 1', sub: '新版', mono: true, titleSize: 10, subSize: 7.5 });
  nodes.push(v1, v2); body.push(v1.svg, v2.svg);
  body.push(cap(52, 140, 'w = 1/(9+1) = 0.1（9:1 = 90/10）', { mono: true, size: 9 }));
  body.push(cap(52, 158, '9:9 = 50/50 · (90,10) 共乘不变 w=0.1', { size: 8.5 }));
  body.push(cap(52, 176, '成员对称无 primary/canary · oldest route 胜', { size: 8.5 }));
  body.push(cap(52, 194, 'group 须同 model name + LoRA adapter set', { size: 8.5 }));
  body.push(cap(52, 212, '否则 GroupDegraded=True（MemberDivergence）', { size: 8, color: 'var(--seal-deep)' }));

  // 右：e(w) 线性图（w 0..0.15 → x360..660；e 0.001..0.004 → y220..80）
  body.push(cap(340, 56, 'e(w) = (1−w)·e_old + w·e_new（式 2，对 w 线性）', { mono: true, size: 9.5 }));
  body.push(`<line class="dia-edge strong" x1="360" y1="220" x2="660" y2="220"/>`);
  body.push(`<line class="dia-edge" x1="360" y1="220" x2="360" y2="80"/>`);
  [[0, 360], [0.05, 460], [0.1, 560], [0.15, 660]].forEach(([w, x]) => body.push(cap(x, 234, String(w), { mono: true, size: 7.5, anchor: 'middle' })));
  [['0.1%', 220], ['0.2%', 173.3], ['0.3%', 126.7], ['0.4%', 80]].forEach(([t, y]) => body.push(cap(354, y + 3, t, { mono: true, size: 7.5, anchor: 'end' })));
  body.push(`<path class="dia-edge strong" d="M360 220 L660 87"/>`);
  body.push(pathPulse('M360 220 L660 87', { dur: 2.2, delay: 0.4 }));
  body.push(`<line class="dia-edge dash" x1="360" y1="173.3" x2="660" y2="173.3" stroke="var(--seal)"/>`);
  body.push(cap(660, 188, 'e_max = 0.2%（预算）', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge dash" x1="465.3" y1="173.3" x2="465.3" y2="220" stroke="var(--seal)"/>`);
  body.push(cap(465, 248, 'w_max≈5.26%', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="560" cy="131.3" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(560, 120, 'e(0.1)=0.29% 撞穿', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  const p1 = node({ id: 'p1', x: 340, y: 260, w: 344, h: 48, role: 'attn', title: '命题 1：w_max = (e_max−e_old)/(e_new−e_old)', sub: '= 0.001/0.019 ≈ 0.0526 → canary 最多 5.26% 流量', mono: true, titleSize: 10.5, subSize: 8 });
  const p2 = node({ id: 'p2', x: 36, y: 260, w: 260, h: 48, role: 'norm', title: '保住 9:1 的条件', sub: 'e_new ≤ (0.002−0.9×0.001)/0.1 = 1.1%', mono: true, titleSize: 10.5, subSize: 8 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);

  body.push(cap(36, 330, '代入章脊（教学构造值）：e_old=0.001（0.1%）· e_new=0.02（2% 回归）· e_max=0.002（0.2% 预算）', { size: 9.5 }));
  body.push(cap(36, 348, 'e_new ≤ e_old 时错误预算不约束 w（任意比例不抬错误率）；e_new=e_old 时式 (3) 分母为零，须用情形二', { size: 9.5 }));
  body.push(cap(36, 366, 'attainment 同形：a(w) = (1−w)·a_old + w·a_new —— 错误率与达标率都是按流量加权的每请求指标，同一笔线性账', { size: 9.5 }));
  body.push(cap(36, 384, 'weight:0 dark deployment 警告：CDS+RDS 同时更新可致瞬断 —— 建议 weight:1 起步暖机（9:1 下约 10% 流量验证全栈）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 402, 'stop=true force-stop：pod 缩 0 释放 GPU，保留资源供 rollback；promote 新版 = force-stop 旧版', { size: 9.5 }));
  body.push(cap(36, 420, 'InferenceService canary：canaryTrafficPercent 仅 Knative；Standard 模式 canary 是 v0.21 新增（#5912，docs 可能滞后）', { size: 9.5 }));

  return scene(720, 436, body, { label: 'canary SLO 线性账：weight 是比例非百分比，9 比 1 归一化得 w 等于 0.1；错误率按流量加权 e(w) 等于 (1 减 w) 乘旧版错误率加 w 乘新版错误率；命题 1 流量上界 w_max 等于预算减旧版除以新版减旧版约 0.0526 即 5.26%；章脊 9 比 1 切 w 等于 0.1 时 e 等于 0.29% 撞穿 0.2% 预算；attainment 同形' }).svg();
}

/* ============================================================
 * 5.2 §4（afterHeading）— KEDA 0↔1 / HPA 1↔N 接线 + SLO-aware 控制律（签名）
 * ============================================================ */
function kedaHpaWiring() {
  const UID = 'c5c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'KEDA 0↔1 / HPA 1↔N 分工：activation 管到零、scaling 管副本数 —— activation 优先于 scaling', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    ['m', 36, '引擎 /metrics', 'vllm:* 指标', 'data'],
    ['prom', 170, 'Prometheus', 'scrape 15-30 s · recording rule', 'proj'],
    ['keda', 304, 'KEDA scaler', 'Prometheus 直查 · poll 30 s', 'op'],
    ['hpa', 438, 'KEDA-owned HPA', 'autoscaling/v2 · 1↔N', 'attn'],
    ['dep', 572, 'Deployment', 'replicas（LWS 调 group 数）', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 48, w: 122, h: 48, role, title, sub, titleSize: 9.5, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 116, 'HPA 算法：n_desired = ceil(n_current × m_current/m_target)，tolerance 0.1 死区防抖；多指标取最大；scaleDown 稳定窗 300 s', { size: 9 }));
  body.push(cap(36, 132, 'scaleUp 默认 max(100%, 4 pods)/15 s；resource 指标走 metrics-server，custom/external 走 Prometheus（adapter 或 KEDA 直查）', { size: 9 }));

  body.push(zone({ x: 36, y: 150, w: 316, h: 104, label: 'Activation phase（0↔1）· KEDA operator' }));
  body.push(cap(52, 184, 'IsActive 判定 · activationThreshold 默认 0', { size: 8.5 }));
  body.push(cap(52, 200, '严格大于才激活 · minReplicaCount≥1 恒 active', { size: 8.5 }));
  body.push(cap(52, 216, 'CPU/mem 不能单独到零（须配 external scaler）', { size: 8.5 }));
  body.push(cap(52, 236, 'v1.37 HPAScaleToZero beta 默认开：object/external 可到零', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 150, w: 316, h: 104, label: 'Scaling phase（1↔N）· 生成的 HPA' }));
  body.push(cap(384, 184, '副本 ≥1 后按指标伸缩（threshold）', { size: 8.5 }));
  body.push(cap(384, 200, '坑：threshold 10 / activation 50 / 指标 40', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 216, '→ 未激活缩到零，「even the HPA requires 4」', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 236, '规避：activationThreshold ≤ threshold（或显式 0）', { size: 8 }));

  body.push(cap(36, 274, 'llm-d SLO-aware 控制律（KEDA+EPP 推荐路径）：s_raw = max(P90 TTFT/500, P90 TPOT/50)，clamp 2.0 + 45 s 平滑', { size: 9.5 }));
  // s 数轴 0..1.0 → x140..620
  body.push(`<line class="dia-edge strong" x1="140" y1="308" x2="620" y2="308"/>`);
  body.push(`<rect class="dia-mx-hot" x="332" y="300" width="72" height="16" rx="3"/>`);
  [[0, 140], [0.4, 332], [0.55, 404], [1.0, 620]].forEach(([s, x]) => body.push(cap(x, 322, String(s), { mono: true, size: 7.5, anchor: 'middle' })));
  body.push(cap(332, 296, 'θ_dn=0.40', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(404, 296, 'θ_up=0.55', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(368, 346, 'hysteresis 死区 [0.40,0.55]：信号抖动不动作防 flap', { size: 8, anchor: 'middle' }));
  body.push(`<circle cx="572" cy="308" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(572, 296, '0.9>0.55 扩', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="356" cy="308" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(356, 362, '0.45 死区不缩', { size: 8, anchor: 'middle' }));
  body.push(pathPulse('M140 308 H620', { dur: 2.4, delay: 0.6 }));

  body.push(cap(36, 384, 'scale-up credit c = r/n_inst：provisioned 8 只 4 ready → c=0.5，扩容信用减半防预热期过扩（n_inst ≠ 每副本 GPU 数 n）', { size: 9.5 }));
  body.push(cap(36, 402, 'llm-d HPA behavior：scale-up max(100%,4 pods)/60 s + 30 s stabilization；scale-down 1 pod/120 s + 180 s window', { size: 9.5 }));
  body.push(cap(36, 420, '信号四族：in-flight load（默认 inflight_requests）/ queue depth / pool saturation / token backlog（后两者须 flowControl gate）', { size: 9 }));
  body.push(cap(36, 438, 'WVA 漂移：llm-d 已 deprecated 旧 WVA 转 KEDA+EPP；KServe v0.21 llmisvc 仍集成 WVA controller（spec.scaling → VariantAutoscaling）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 456, '多机推理伸缩单位是 group：LWS scale 子资源调 replicas（70B TP16 size 2，replicas 3 → 6 pod/48 GPU），gang 保组完整（§7）', { size: 9 }));

  return scene(720, 472, body, { label: 'KEDA 与 HPA 接线：引擎 metrics 经 Prometheus 到 KEDA Prometheus scaler 直查，生成并拥有 HPA 调 Deployment 副本；activation phase 管 0 到 1 按 IsActive 严格大于激活阈值，scaling phase 管 1 到 N；activation 优先于 scaling，指标 40 低于激活阈值 50 即缩到零；v1.37 HPAScaleToZero beta 默认开 object external 可到零；llm-d SLO-aware 控制律 hysteresis 0.55 与 0.40 死区，scale-up credit c 等于 r 除 n_inst 等于 0.5 防过扩' }).svg();
}

/* ============================================================
 * 5.2 §5（afterHeading）— scale-to-zero break-even：I* SLO 罚主导（签名）
 * ============================================================ */
function breakEven() {
  const UID = 'c5d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'scale-to-zero break-even（命题 1）：I* = t_cold + P/(u_P·n) —— SLO 罚主导，不是冷启动时间', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, 'I* 三档（u_P=2 USD/GPU-h · n=1 · t_cold=60 s）', { size: 9.5 }));
  const rows = [
    ['P=0', 64, [[60, 'soft']], 'I*=60 s（空闲>60 s 即值）', false],
    ['P=0.01', 96, [[60, 'soft'], [18, 'seal']], 'I*=78 s（罚抬 18 s）', false],
    ['P=1.0', 128, [[60, 'soft'], [1800, 'seal']], 'I*=1860 s（31 min）', true],
  ];
  rows.forEach(([lab, y, segs, note, hot]) => {
    body.push(cap(140, y + 15, lab, { mono: true, size: 9, anchor: 'end' }));
    let x = 150;
    segs.forEach(([w, tone]) => {
      const pw = Math.max(2, w * 0.07);
      body.push(`<rect class="dia-bar dia-bar-${tone}" x="${x}" y="${y}" width="${pw.toFixed(1)}" height="20" rx="3"/>`);
      x += pw + 3;
    });
    body.push(cap(x + 5, y + 15, note, { mono: true, size: 8.5, color: hot ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(150, 162, 't_cold 60 + P/(u_P·n)；P=1 时 96.8% 是罚', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="170" width="10" height="8" rx="2"/>`);
  body.push(cap(164, 178, 't_cold', { size: 7.5 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="210" y="170" width="10" height="8" rx="2"/>`);
  body.push(cap(224, 178, 'SLO 罚 P/(u_P·n)', { size: 7.5 }));

  body.push(zone({ x: 400, y: 48, w: 284, h: 130, label: 'per-cycle 成本对账（Ī=300 s）' }));
  body.push(cap(416, 84, '常驻：u_P·n·Ī = 0.1667 USD', { mono: true, size: 9 }));
  body.push(cap(416, 102, 'zero：u_P·n·t_cold + P = 0.0333+0.01', { mono: true, size: 9 }));
  body.push(cap(416, 120, '= 0.0433 USD → 每 cycle 净省 0.1233', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(416, 140, 'loading 期 GPU 已分配要付费（非免费省闲置）', { size: 8 }));
  body.push(cap(416, 158, 'Ī > I* 才值得缩到零（P=0.01 → I*=78 s）', { size: 8 }));

  body.push(cap(36, 200, '频率形式（式 3）：Δ = f·u_P·n·(Ī − I*) —— 可行对 Ī=300 s · f=6 次/h（教学构造）', { size: 9.5 }));
  const f1 = node({ id: 'f1', x: 36, y: 216, w: 316, h: 52, role: 'norm', title: 'Δ = 6×(2/3600)×222 ≈ 0.74 USD/h', sub: 'I_tot = f·Ī = 1800 s = H/2（半时 idle 可行）', mono: true, titleSize: 10.5, subSize: 8 });
  const f2 = node({ id: 'f2', x: 368, y: 216, w: 316, h: 52, role: 'attn', title: '守恒两道：f·Ī ≤ H · Δ ≤ u_P·n·H', sub: '1.0 − 0.26 = 0.74 ≤ 2 USD/h ✓ · f ≤ H/Ī = 12 次/h', mono: true, titleSize: 10.5, subSize: 8 });
  nodes.push(f1, f2); body.push(f1.svg, f2.svg);
  body.push(edge(f1, f2, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(f2.left[0], f2.left[1], 1, 0));
  body.push(cap(36, 290, '坑：Ī=300 配 f=26.67 → I_tot≈8001 s > 3600 s/h 且 Δ≈3.29 > 2 USD/h，违反两道守恒 —— 先由 f ≤ H/Ī 定频率上界', { size: 9, color: 'var(--seal-deep)' }));

  // Poisson f(λ) 曲线（λ 0..0.12 → x140..560；f 0..50 → y400..330）
  body.push(cap(36, 310, '冷启动频率非单调（命题 2）：f(λ) = 3600·λ·e^(−λ·t_grace)，峰在 λ = 1/t_grace', { size: 9.5 }));
  body.push(`<line class="dia-edge" x1="140" y1="400" x2="560" y2="400"/>`);
  body.push(`<path class="dia-edge strong" d="M140 400 C160 380 165 365 175 363 S230 338 257 338 S300 342 315 344 S450 372 490 375 S545 382 560 384"/>`);
  body.push(pathPulse('M140 400 C160 380 165 365 175 363 S230 338 257 338 S300 342 315 344 S450 372 490 375 S545 382 560 384', { dur: 2.6, delay: 0.8 }));
  body.push(`<line class="dia-edge dash" x1="257" y1="338" x2="257" y2="400" stroke="var(--seal)"/>`);
  body.push(cap(257, 330, '峰 λ=1/30≈0.0333', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(330, 336, 'f_peak=120e⁻¹≈44.15/h', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(175, 356, '26.67', { mono: true, size: 7, anchor: 'middle' }));
  body.push(cap(490, 368, '17.92', { mono: true, size: 7, anchor: 'middle' }));
  body.push(cap(150, 394, '3.49', { mono: true, size: 7 }));
  [[0, 140], [0.0333, 257], [0.1, 490]].forEach(([l, x]) => body.push(cap(x, 412, String(l), { mono: true, size: 7, anchor: 'middle' })));
  body.push(cap(580, 348, 't_grace=30 s', { mono: true, size: 8 }));
  body.push(cap(580, 364, 'f_peak 区别于', { size: 8 }));
  body.push(cap(580, 378, '8.5 f_max（故障', { size: 8 }));
  body.push(cap(580, 392, '比例，无量纲）', { size: 8 }));

  body.push(cap(36, 436, 'P 货币化三来源（教学参数）：SLA 违约赔偿 / 流失收入 / attainment 下降隐性成本 —— 交互式 LLM 的 P 重、离线批处理 P≈0', { size: 9.5 }));
  body.push(cap(36, 454, '冗余 quota 与 scale-to-zero 互斥：缩到零在线容量为 0，u_quota 瞬时为 0 —— 高 SLO 要冗余常驻，低 SLO 可中断才考虑缩零', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 470, body, { label: 'scale-to-zero 盈亏平衡：命题 1 平衡间隙 I 星等于冷启动时间加 SLO 罚除以时价乘 GPU 数；u_P 等于 2、n 等于 1、t_cold 等于 60 秒时 P 等于 0 得 60 秒、P 等于 0.01 得 78 秒、P 等于 1 得 1860 秒其中 96.8% 是罚，SLO 罚主导；频率形式可行对 Ī 等于 300 秒 f 等于 6 次每小时节省 0.74 USD 每小时，满足 f 乘 Ī 小于等于 H 与节省小于等于常驻总成本两道守恒；冷启动频率 Poisson 非单调峰在 λ 等于 1 除 t_grace' }).svg();
}

/* ============================================================
 * 5.2 §6（afterHeading）— 冷启动四段分解 + 官方数字口径（签名）
 * ============================================================ */
function coldStartDecomp() {
  const UID = 'c5e';
  const body = [];

  body.push(cap(36, 24, '冷启动四段分解（式 5）：t_cold = t_sched + t_image + t_load + t_warm —— 大头是加载与预热', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '教学构造（NVMe 3 GB/s · 镜像已缓存）：t_load = W/BW_load（式 6）', { size: 9 }));
  // 8B / 70B 四段条（unit 6 px/s）
  const seg8 = [[2, 'soft'], [0.01, 'soft'], [5.3, 'warm'], [20, 'ink']];
  const seg70 = [[2, 'soft'], [0.01, 'soft'], [46.7, 'warm'], [30, 'ink']];
  [[seg8, 64, '8B', '2+0+5.3+20 ≈ 27 s（W=16 GB）'], [seg70, 94, '70B', '≈79 s（W=140 GB）']].forEach(([segs, y, lab, note]) => {
    body.push(cap(140, y + 13, lab, { mono: true, size: 9, anchor: 'end' }));
    let x = 150;
    segs.forEach(([w, tone]) => {
      const pw = Math.max(2, w * 5.5);
      body.push(`<rect class="dia-bar dia-bar-${tone}" x="${x}" y="${y}" width="${pw.toFixed(1)}" height="18" rx="3"/>`);
      x += pw + 3;
    });
    body.push(cap(x + 5, y + 13, note, { mono: true, size: 8.5 }));
  });
  body.push(cap(150, 128, 'sched 2 · image 0（缓存）· load 5.3/46.7 · warm 20/30 —— 60 s 通用值介于 8B/70B 教学占位', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="138" width="10" height="8" rx="2"/>`);
  body.push(cap(164, 146, 'sched/image', { size: 7.5 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="230" y="138" width="10" height="8" rx="2"/>`);
  body.push(cap(244, 146, 'load', { size: 7.5 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="280" y="138" width="10" height="8" rx="2"/>`);
  body.push(cap(294, 146, 'warm', { size: 7.5 }));

  body.push(zone({ x: 36, y: 164, w: 648, h: 126, label: 'llm-d GKE Pod Snapshot（Qwen3-32B/H100 · vLLM v0.26.0 · [C] 官方 guide）' }));
  body.push(cap(52, 198, '冷启动 277.4 s（4m37s）= 三段（和 277.3 s）；image pull 4.0 s 是计时窗口前的独立段（四段实和 281.3 s）', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="52" y="216" width="6" height="20" rx="2"/>`);
  body.push(cap(55, 248, 'image pull 4.0（窗口前）', { size: 7.5 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="76" y="216" width="120" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="199" y="216" width="208" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="410" y="216" width="116" height="20" rx="3"/>`);
  body.push(cap(136, 210, 'container+import 75.1', { size: 7.5, anchor: 'middle' }));
  body.push(cap(303, 210, 'download+load 129.8（61.03 GiB）', { size: 7.5, anchor: 'middle' }));
  body.push(cap(468, 210, 'engine init 72.4', { size: 7.5, anchor: 'middle' }));
  body.push(cap(540, 228, 'restore 18.0 s', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="540" y="232" width="29" height="12" rx="3"/>`);
  body.push(cap(576, 242, '= 14.0+4.0 → 15.4×', { mono: true, size: 8 }));
  body.push(cap(52, 278, '快照制作另含 sleep 17.4 + checkpoint+upload 33.2（65.73 GiB）一次性开销；15.4× = 277.4/18.0，「one data point, not a specification」', { size: 8.5 }));

  body.push(cap(36, 310, '官方披露（各数只在自身口径有效，禁跨表横比）：', { size: 9.5, weight: '650' }));
  body.push(cap(36, 328, 'KServe LocalModelCache：15-20 min → ~1 min（[C] 文档声明，无 methodology）', { size: 9 }));
  body.push(cap(36, 346, 'Dynamo fast-loading：554 GiB/TP16 ~76 min→~5 min（官方 ~14×；76/5=15.2 整数派生比非披露倍数）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 364, 'llm-d ModelExpress P2P：70.6 GB/worker HBM→HBM 2.7 s @~210 Gbps（[B] CoreWeave H200+IB 环境特定）', { size: 9 }));
  body.push(cap(36, 382, 'llm-d SLO-aware warmup：decode torch-compile cache + startupProbe ~2m15s → ~100 s（[C]）', { size: 9 }));

  body.push(cap(36, 408, '加载路径差（同一 70.6 GB，[B] 口径）：P2P HBM 2.7 s（~26 GB/s）/ fastsafetensors NFS 11.6 s（~6.1）/ default NFS 22.6 s（~3.1）', { size: 9 }));
  body.push(cap(36, 426, 'P2P 比 NFS default 快约 8×（22.6/2.7）：把「存储读+H2D」换成 HBM→HBM 网络直传 —— 换硬件/网络即变，禁与 Dynamo/Lustre 横比', { size: 9 }));
  body.push(cap(36, 444, '压段清单：LocalModelCache→t_load · KernelCache→t_warm · Modelcar→t_image · Pod Snapshot 跳过 load+init · streamer→BW_load', { size: 9 }));
  body.push(cap(36, 462, '优化冷启动攻 t_load 与 t_warm，不是调度；五行硬件/模型/并行/路径各不同，15.4× 与 14× 不是「谁更快」是各自口径压缩比', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 478, body, { label: '冷启动四段分解 t_cold 等于调度加拉镜像加载权重加预热；教学 8B 约 27 秒 70B 约 79 秒大头是加载与预热；llm-d GKE Pod Snapshot 冷启动 277.4 秒等于 container import 75.1 加 download load 129.8 加 engine init 72.4 三段和 277.3 秒，image pull 4.0 秒是计时窗口前独立段，restore 仅 18 秒得 15.4 倍；Dynamo fast-loading 554 GiB 约 76 分到 5 分官方约 14 倍，76 除 5 等于 15.2 是整数派生比非披露；官方数字禁跨表横比' }).svg();
}

/* ============================================================
 * 5.2 §8（afterHeading）— drain 时间线：readiness/preStop 并行 + PDB（签名）
 * ============================================================ */
function drainTimeline() {
  const UID = 'c5f';
  const body = [];

  body.push(cap(36, 24, 'drain 时间线：readiness 摘除与 preStop 并行（t=0 两路）—— endpoint 传播到位在 t≈0+，非 sleep 之后', { size: 12, color: 'var(--ink-soft)' }));

  // 主轴 t 0..60 → x60..660（10 px/s），y210
  body.push(`<line class="dia-edge strong" x1="60" y1="210" x2="660" y2="210"/>`);
  [[0, 60, 56, 'end'], [5, 110, 106, 'end'], [60, 660, 664, 'start']].forEach(([t, x, lx, an]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="205" x2="${x}" y2="215"/>`);
    body.push(cap(lx, 202, `t=${t}`, { mono: true, size: 7, anchor: an }));
  });
  // readiness lane（上）
  body.push(`<path class="dia-edge" d="M60 210 V100 H100"/>`);
  body.push(arrowHead(100, 100, 1, 0));
  body.push(pathPulse('M60 210 V100 H100', { dur: 1.4, delay: 0 }));
  body.push(cap(60, 88, 'readiness 置 False → EndpointSlice 摘除（异步传播）', { size: 8.5 }));
  body.push(cap(110, 104, 't≈0+ 传播到位 → 网关停派新请求（与 preStop 并行）', { size: 8.5, color: 'var(--seal-deep)' }));
  // preStop lane（中）
  body.push(`<rect class="dia-bar dia-bar-soft" x="60" y="132" width="50" height="16" rx="3"/>`);
  body.push(cap(120, 144, 'preStop sleep 5 s —— 等 endpoint 传播完成（必要段，非可选优化）', { size: 8.5 }));
  // in-flight lane（下）
  body.push(`<rect class="dia-bar dia-bar-warm" x="110" y="168" width="180" height="16" rx="3"/>`);
  body.push(pathPulse('M110 176 H290', { dur: 1.6, delay: 0.5 }));
  body.push(cap(300, 180, '在途 decode 收尾 + 引擎 grace：剩余 KV 一次性转发（8.5 式 6，ms 级）', { size: 8.5 }));
  // SIGTERM / 退出 / SIGKILL
  body.push(`<line class="dia-edge strong" x1="110" y1="150" x2="110" y2="210"/>`);
  body.push(cap(110, 232, 't=5 SIGTERM', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(300, 232, 't≈5+ 在途清空 → 进程退出', { size: 8, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="660" y1="150" x2="660" y2="210" stroke="var(--seal)"/>`);
  body.push(cap(660, 232, 't=60 SIGKILL 强杀上限', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(60, 258, 't=0 删除 pod / HPA scale-down 触发 —— readiness 摘除与 preStop 两路并行启动', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 280, w: 316, h: 84, label: 'PDB 只挡 eviction（voluntary）' }));
  body.push(cap(52, 314, 'minAvailable/maxUnavailable · best-effort 可违反', { size: 8.5 }));
  body.push(cap(52, 330, '不挡 HPA scale-down / rolling update（不经 eviction API）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 346, '保最小副本用 minReplicas / 冗余 quota（8.5 recap）', { size: 8.5 }));
  body.push(zone({ x: 368, y: 280, w: 316, h: 84, label: 'terminationGracePeriodSeconds' }));
  body.push(cap(384, 314, '默认 30 s · SIGTERM 后等待 · preStop 在 SIGTERM 前', { size: 8.5 }));
  body.push(cap(384, 330, 'LLM 长输出收尾数十秒，默认 30 s 往往不够须调大', { size: 8.5 }));
  body.push(cap(384, 346, '须 ≥ 最长在途收尾 + 迁移时间，否则 SIGKILL 丢请求', { size: 8.5 }));

  body.push(cap(36, 384, '各平台 scale-down 语义：Dynamo worker 终止不等 in-flight（min_endpoint 兜底 + --migration-limit 迁移）', { size: 9 }));
  body.push(cap(36, 402, 'AIBrix drain-before-delete（draining 标签 + timeout）· KServe force-stop（stop=true 缩 0 保 rollback）· DeepInfer grace 1 min 转发', { size: 9 }));
  body.push(cap(36, 420, '口径对账：8.5 grace 迁移暴露 ms 级（引擎层），K8S grace window s 级上限（平台层）—— 平台给足窗口，引擎窗口内 ms 级迁移', { size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 436, body, { label: 'drain 时间线：t 等于 0 删除 pod 触发 readiness 置 False 经 EndpointSlice 摘除与 preStop sleep 5 秒两路并行，endpoint 传播到位在 t 约 0 加网关停派新请求并非 sleep 之后；t 等于 5 preStop 结束发 SIGTERM 在途请求继续 decode 并由引擎 grace 毫秒级转发剩余 KV，t 约 5 加在途清空进程退出，t 等于 60 SIGKILL 强杀上限；PDB 只挡 eviction 不挡 HPA scale-down，保最小副本用 minReplicas' }).svg();
}

/* ============================================================
 * 5.3 §2（afterHeading）— PD 四形态对照（签名）
 * ============================================================ */
function pdFourForms() {
  const UID = 'c5g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'PD 分离四形态：同一原理，四套 CRD —— 普通 Deployment 表达不了配比锁定/原子升级/role 路由', { size: 12, color: 'var(--ink-soft)' }));

  const lanes = [
    ['LWS DisaggregatedSet', 'disaggregatedset.x-k8s.io/v1', '每 role 一个子 LWS', 'role 名 prefill/decode · label 选', 'proj',
      ['RoleScaler /scale per-role（KEP-849）', 'ratio-preserving lockstep rollout', 'KV 由上层（llm-d）接 NIXL'], false],
    ['llm-d v1.0', '单 InferencePool + DisaggregatedSet', 'llm-d.ai/role 标签', '+ decode routing sidecar', 'data',
      ['per-role replicas / patch-prefill/decode', 'NIXL TCP 5600 side-channel', 'SGLang bootstrap 8998'], false],
    ['Dynamo DGD', 'nvidia.com/v1beta1', 'ComponentType 严格 enum', 'prefill/decode 一等值（v1beta1）', 'attn',
      ['独立 replicas + planner 自动', 'NIXL VRAM→VRAM · 多机 Grove/LWS', 'subComponentType 是 v1alpha1 workaround'], true],
    ['AIBrix StormService', '→RoleSet→PodSet 三层', 'Replica / Pooled Mode', '+ standard pod overflow', 'cache',
      ['Pooled role 独立伸缩 = 设计意图', 'autoscaling 未落地（Issue #1260）', 'LMCache / NIXL（kvRole producer/consumer）'], true],
  ];
  lanes.forEach(([p, psub, f, fsub, role, notes, hot], i) => {
    const y = 50 + i * 88;
    body.push(zone({ x: 36, y: y - 6, w: 648, h: 80 }));
    const a = node({ id: `p${i}`, x: 48, y, w: 140, h: 68, role, title: p, sub: psub, titleSize: 9.5, subSize: 6.8 });
    const b = node({ id: `f${i}`, x: 200, y, w: 230, h: 68, role: 'plain', title: f, sub: fsub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(a, b); body.push(a.svg, b.svg);
    body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    notes.forEach((t, j) => body.push(cap(448, y + 18 + j * 18, t, { size: 8.5, color: hot && j === (i === 2 ? 2 : 1) ? 'var(--seal-deep)' : undefined })));
  });

  body.push(cap(36, 420, '共同底座 LWS：组级滚动 + all-or-nothing restart；DisaggregatedSet 是 LWS 之上多 role 编排层（KEP-766，v0.11.1 引入）', { size: 9.5 }));
  body.push(cap(36, 438, '选型先定底座（要不要 lockstep/RoleScaler），再定编排（路由/planner/KV）；部署形态与引擎选型正交（底下仍 vLLM/SGLang/TRT-LLM）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 456, 'GIE InferencePool（GA）+ LWS/DisaggregatedSet 正在成为事实标准底座；KServe spec.prefill 建在 llm-d 层之上（5.1）', { size: 9.5 }));

  return scene(720, 472, body, { label: 'PD 分离四种 K8S 部署形态对照：LWS DisaggregatedSet 每 role 一个子 LWS 配 RoleScaler 与 ratio-preserving lockstep；llm-d 单 InferencePool 加 llm-d.ai/role 标签加 decode routing sidecar，NIXL TCP 5600；Dynamo DGD nvidia.com/v1beta1 ComponentType 严格 enum，subComponentType 是 v1alpha1 workaround；AIBrix StormService 到 RoleSet 到 PodSet 三层，Pooled role 独立伸缩是设计意图 autoscaling 未落地 Issue 1260；共同底座 LWS，部署形态与引擎选型正交' }).svg();
}

/* ============================================================
 * 5.3 §2（block 0）— DisaggregatedSet：role → 子 LWS + lockstep
 * ============================================================ */
function disaggregatedSet() {
  const UID = 'c5h';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'DisaggregatedSet（KEP-766）：role → 子 LWS，ratio-preserving lockstep —— 补 Deployment 缺的三件事', { size: 12, color: 'var(--ink-soft)' }));

  const ds = node({ id: 'ds', x: 220, y: 48, w: 280, h: 52, role: 'proj', title: 'DisaggregatedSet', sub: 'spec.roles=[prefill,decode] · slices=1', mono: true, titleSize: 12, subSize: 8 });
  nodes.push(ds); body.push(ds.svg);
  body.push(cap(360, 124, 'orchestrates（label 选，勿硬编码名）', { size: 8.5, anchor: 'middle' }));

  body.push(zone({ x: 36, y: 140, w: 316, h: 130, label: '子 LWS <ds>-<slice>-<rev>-prefill' }));
  body.push(zone({ x: 368, y: 140, w: 316, h: 130, label: '子 LWS <ds>-<slice>-<rev>-decode' }));
  [['leader', 52], ['worker', 140], ['worker', 228]].forEach(([t, x]) => {
    body.push(`<g class="dia-node dia-node-attn"><rect x="${x}" y="176" width="80" height="36" rx="6"/></g>`);
    body.push(cap(x + 40, 198, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  [['leader', 384], ['worker', 472], ['worker', 560]].forEach(([t, x]) => {
    body.push(`<g class="dia-node dia-node-norm"><rect x="${x}" y="176" width="80" height="36" rx="6"/></g>`);
    body.push(cap(x + 40, 198, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(52, 232, 'leader + workers（a_P）· TP=1', { size: 8.5 }));
  body.push(cap(52, 252, 'RoleScaler /scale（prefill）← HPA/KEDA', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 232, 'leader + workers（a_D）· TP=4', { size: 8.5 }));
  body.push(cap(384, 252, 'RoleScaler /scale（decode）← HPA/KEDA', { size: 8, color: 'var(--seal-deep)' }));

  body.push(edge(ds, [194, 140], { nodes, portFrom: ds.bottom, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'p' }));
  body.push(arrowHead(194, 140, 0, 1));
  body.push(edge(ds, [526, 140], { nodes, portFrom: ds.bottom, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'd' }));
  body.push(arrowHead(526, 140, 0, 1));
  // KV 交接 NIXL（prefill → decode）
  body.push(`<path class="dia-edge strong" d="M340 194 H380" stroke="var(--seal)"/>`);
  body.push(arrowHead(380, 194, 1, 0));
  body.push(pathPulse('M340 194 H380', { dur: 0.9, delay: 0.8, r: 3.4 }));

  const lock = node({ id: 'lock', x: 36, y: 290, w: 648, h: 48, role: 'norm', title: 'lockstep rollout：P:D 比例锁定 + 版本同步推进（revision-aware）', sub: 'rolloutStrategy 默认 maxSurge 0 / maxUnavailable 1 · 2-10 role · KV 交接 prefill ─NIXL─► decode（§5）', titleSize: 11, subSize: 8 });
  nodes.push(lock); body.push(lock.svg);
  body.push(edge([194, 270], lock, { nodes, portTo: [250, 290], pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'lp' }));
  body.push(arrowHead(250, 290, 0, 1));
  body.push(edge([526, 270], lock, { nodes, portTo: [470, 290], pulse: true, dur: 1.0, delay: 1.5, uid: UID, eid: 'ld' }));
  body.push(arrowHead(470, 290, 0, 1));

  body.push(cap(36, 356, '补三件事：① ratio-preserving lockstep（升级期配比不漂、版本同步，防 KV 布局/协议不兼容）', { size: 9.5 }));
  body.push(cap(36, 374, '② per-role RoleScaler /scale（scaling.mode=External 时 controller 自动建 per-role scaler）—— xPyD 运行态调节接口（§4.3）', { size: 9.5 }));
  body.push(cap(36, 392, '③ slices 复制拓扑 + subRoles（KEP-960，Ordinal/Hash group identity）做 routing pool 分区；scaling during rollout KEP-1022', { size: 9.5 }));
  body.push(cap(36, 410, '需 LWS controller v0.11.1+ enableDisaggregatedSet=true（v1.0.0 是 LWS GA 版，非 DisaggregatedSet 引入版）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 428, '为什么 lockstep：P 升新版 D 仍旧版 → KV 布局/传输协议可能不兼容；配比漂移 → 一池过载另一池闲置（§4 算账）', { size: 9.5 }));

  return scene(720, 444, body, { label: 'DisaggregatedSet KEP-766 编排多个子 LWS 每 role 一个，spec.roles prefill decode，子 LWS 命名 ds-slice-rev-role 用 label 选；prefill 子 LWS leader 加 workers TP1，decode TP4，各配 RoleScaler scale 子资源供 HPA KEDA target；lockstep rollout 锁定 P D 比例并版本同步推进，默认 maxSurge 0 maxUnavailable 1；KV 交接 prefill 经 NIXL 到 decode；需 LWS v0.11.1 加 enableDisaggregatedSet' }).svg();
}

/* ============================================================
 * 5.3 §3（block 1）— Dynamo 三通信平面 + KV 数据面 NIXL（签名）
 * ============================================================ */
function dynamoThreePlanes() {
  const UID = 'c5i';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Dynamo 三通信平面：discovery / request / event 三通道分离 —— KV 数据面走 NIXL 直传，不经三平面', { size: 12, color: 'var(--ink-soft)' }));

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
  body.push(`<path class="dia-edge dash" d="M460 140 C360 120 280 150 186 195"/>`);
  body.push(arrowHead(186, 195, -1, 0.3));
  body.push(pathPulse('M460 140 C360 120 280 150 186 195', { dur: 1.8, delay: 0 }));
  body.push(cap(320, 128, 'discovery：DynamoWorkerMetadata + EndpointSlice', { size: 8, anchor: 'middle' }));
  // request（frontend → workers，实线）
  body.push(`<path class="dia-edge strong" d="M186 215 C300 215 340 148 460 148"/>`);
  body.push(`<path class="dia-edge strong" d="M186 215 C300 215 340 308 460 308"/>`);
  body.push(arrowHead(460, 148, 1, 0));
  body.push(arrowHead(460, 308, 1, 0));
  body.push(pathPulse('M186 215 C300 215 340 148 460 148', { dur: 1.4, delay: 0.4 }));
  body.push(pathPulse('M186 215 C300 215 340 308 460 308', { dur: 1.4, delay: 0.7 }));
  body.push(cap(320, 212, 'request plane：tcp（默认）/nats', { size: 8, anchor: 'middle' }));
  // event（worker → frontend，虚线）
  body.push(`<path class="dia-edge dash" d="M460 320 C340 345 270 290 186 235"/>`);
  body.push(arrowHead(186, 235, -1, -0.3));
  body.push(pathPulse('M460 320 C340 345 270 290 186 235', { dur: 1.8, delay: 0.9 }));
  body.push(cap(320, 352, 'event plane：zmq（默认）/nats · KV events/FPM（两 worker 均 emit）', { size: 8, anchor: 'middle' }));
  // KV 数据面 NIXL（prefill → decode，竖直，不经三平面）
  body.push(`<path class="dia-edge strong" d="M570 176 V280" stroke="var(--seal)"/>`);
  body.push(arrowHead(570, 280, 0, 1));
  body.push(pathPulse('M570 176 V280', { dur: 1.2, delay: 1.2 }));
  body.push(cap(580, 226, 'KV 数据面：NIXL', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(580, 240, 'VRAM→VRAM 直传', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(580, 254, '（不经三平面，§5）', { size: 8 }));

  body.push(cap(36, 370, '三平面分离动机：discovery 小字节控制面 / request 请求热路径 / event 高频遥测 —— 带宽/延迟/可靠性诉求不同，混一条通道互相干扰', { size: 9.5 }));
  body.push(cap(36, 388, 'K8S 后端用原生 API 对象做发现（免额外 etcd）；bare-metal 才用 etcd（lease 剔 stale）；env DYN_DISCOVERY_BACKEND=kubernetes', { size: 9.5 }));
  body.push(cap(36, 406, 'ComponentType v1beta1 严格 enum：frontend/worker/prefill/decode/planner/epp/lpx（prefill/decode 一等值）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 424, 'subComponentType 是 v1alpha1 workaround；docs overview 页滞后，以 deploy-with-dgd.md（v1beta1）+ 源码为准', { size: 9.5 }));
  body.push(cap(36, 442, '多机组件（nodeCount>1）须 Grove+KAI（默认）或 LWS+Volcano，无则 operator 硬报错；rank 别名 DYNAMO_RANK/DYNAMO_LEADER_ADDRESS', { size: 9.5 }));
  body.push(cap(36, 460, 'planner 更新 desired counts → operator reconcile 增删 Pod；scale-down 不等 in-flight（min_endpoint 兜底，5.2 §9）', { size: 9.5 }));

  return scene(720, 476, body, { label: 'Dynamo 三通信平面：Dynamo Operator watch DGD reconcile 创建 frontend ClusterIP Service 8000；discovery 平面 worker 经 DynamoWorkerMetadata 加 EndpointSlice 注册到 frontend，request 平面 tcp 默认 nats 转发请求到 prefill decode worker，event 平面 zmq 默认 nats 回传 KV events 与 FPM；KV 数据面走 NIXL VRAM 到 VRAM 直传不经三平面；ComponentType v1beta1 严格 enum，subComponentType 是 v1alpha1 workaround；多机须 Grove 加 KAI 或 LWS 加 Volcano 否则硬报错' }).svg();
}

/* ============================================================
 * 5.3 §4（afterHeading）— 部署格点 + KV 带宽需求（签名）
 * ============================================================ */
function deployLattice() {
  const UID = 'c5j';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '部署格点（命题 1）：实例粒度把连续配比量子化 —— ceil sizing 给最小 GPU 部署，粒度越大取整损失越大', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'x* = ceil(R/h_P) · y* = ceil(R/h_D) · n_GPU* = x*·a_P + y*·a_D ≥ R/G*（G* = g_P·g_D/(g_P+g_D)，recap 8.2 式 3）', { mono: true, size: 9 }));

  body.push(zone({ x: 36, y: 70, w: 316, h: 100, label: 'a_P=a_D=1（单卡实例 · R=10 rps）' }));
  [['P', 52, 'attn'], ['P', 124, 'attn'], ['D', 196, 'norm']].forEach(([t, x, role]) => {
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="104" width="64" height="30" rx="6"/></g>`);
    body.push(cap(x + 32, 123, t, { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(cap(52, 150, 'x*=ceil(10/5.6)=2 · y*=ceil(10/10)=1', { mono: true, size: 8 }));
  body.push(cap(52, 164, 'n_GPU*=3 · G_dep=3.33 · 下界 2.79 → 损失 7%', { size: 8 }));
  body.push(zone({ x: 368, y: 70, w: 316, h: 100, tone: 'seal', label: 'a_P=a_D=4（TP=4 实例 · 同 R=10）' }));
  [['P（TP=4）', 384, 'attn'], ['D（TP=4）', 536, 'norm']].forEach(([t, x, role]) => {
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="104" width="136" height="30" rx="6"/></g>`);
    body.push(cap(x + 68, 123, t, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(384, 150, 'x*=ceil(10/22.4)=1 · y*=ceil(10/40)=1', { mono: true, size: 8 }));
  body.push(cap(384, 164, 'n_GPU*=8 · R_sys=22.4 · G_dep=2.8 → 损失 22%', { size: 8, color: 'var(--seal-deep)' }));

  const g1 = node({ id: 'g1', x: 36, y: 190, w: 316, h: 48, role: 'norm', title: '连续下界仍 2.79 GPU', sub: 'a=1 部署 3 GPU（取整 +7%）', mono: true, titleSize: 11, subSize: 8 });
  const g2 = node({ id: 'g2', x: 368, y: 190, w: 316, h: 48, role: 'attn', title: 'provisioning 开销 2.87×', sub: 'a=4 部署 8 GPU —— 格点稀疏离平衡线远', mono: true, titleSize: 11, subSize: 8 });
  nodes.push(g1, g2); body.push(g1.svg, g2.svg);
  body.push(edge(g1, g2, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'g' }));
  body.push(arrowHead(g2.left[0], g2.left[1], 1, 0));
  body.push(cap(36, 258, '口径注：假设 g_P/g_D 不随实例并行度变（隔离取整效应）；实际 TP=4 通信折损须 profiling（recap 8.1），此处只演示粒度→取整结构效应', { size: 9 }));

  body.push(cap(36, 280, 'KV 聚合 egress 需求（式 1）：BW_KV = λ·κL·T_in —— 8B 章脊 κL=131072 B/token · T_in=4096 · λ=10', { size: 9.5 }));
  const k1 = node({ id: 'k1', x: 36, y: 296, w: 200, h: 48, role: 'data', title: '每请求 KV 0.537 GB', sub: '聚合 5.37 GB/s = 42.9 Gbps', mono: true, titleSize: 10, subSize: 7.5 });
  const k2 = node({ id: 'k2', x: 252, y: 296, w: 200, h: 48, role: 'proj', title: 'n_P=2 → 每 P-GPU 2.68', sub: 'GB/s < BW* 4.05（未持续饱和）', mono: true, titleSize: 10, subSize: 7.5 });
  const k3 = node({ id: 'k3', x: 468, y: 296, w: 216, h: 48, role: 'norm', title: 'RDMA 50 GB/s 够', sub: 'TCP 0.2 GB/s 不够（聚合 5.37）', mono: true, titleSize: 10, subSize: 7.5 });
  nodes.push(k1, k2, k3); body.push(k1.svg, k2.svg, k3.svg);
  body.push(edge(k1, k2, { nodes, pulse: true, dur: 1.1, delay: 0.8, uid: UID, eid: 'k1' }));
  body.push(arrowHead(k2.left[0], k2.left[1], 1, 0));
  body.push(edge(k2, k3, { nodes, pulse: true, dur: 1.1, delay: 1.1, uid: UID, eid: 'k2' }));
  body.push(arrowHead(k3.left[0], k3.left[1], 1, 0));
  body.push(cap(36, 364, '式 (1) 是到达率驱动的实际聚合 egress（随 λ）；BW* 是算力饱和完全隐藏的 per-GPU 峰值 —— 仅 P 池持续饱和时式 (1)/n_P = BW*，勿混', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 388, 'xPyD 运行态调节四接口：DisaggregatedSet RoleScaler /scale · Dynamo runtime register/deregister + planner · llm-d per-role patch', { size: 9 }));
  body.push(cap(36, 406, 'AIBrix Pooled role 独立伸缩是设计意图，autoscaling 未落地（Issue #1260，spec.replicas>1 被拒）—— 现只能手动调 RoleSet replicas', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 424, '独立伸缩须配 ratio 约束或外部控制器：配比偏离平衡线 R_sys=min(n_P·g_P, n_D·g_D) 受短板限制，长板池闲置（recap 8.2 命题 2）', { size: 9 }));
  body.push(cap(36, 442, 'llm-d 官方 xPyD 示例：gpt-oss-120b 5k ISL/250 OSL → 8 个 TP=1 prefill + 2 个 TP=4 decode（16 GPU）', { size: 9 }));

  return scene(720, 458, body, { label: 'PD 部署格点命题 1：整数实例 ceil sizing 给最小 GPU 部署，单卡实例 a 等于 1 时 R 等于 10 需 2 prefill 加 1 decode 共 3 GPU，连续下界 2.79 取整损失 7%；TP4 实例 a 等于 4 需 1 加 1 共 8 GPU，provisioning 开销 2.87 倍损失 22%，粒度越大格点越稀疏；KV 聚合 egress 需求 BW_KV 等于 λ 乘 κL 乘 T_in，8B 章脊得 5.37 GB/s 即 42.9 Gbps，每 P-GPU 2.68 小于 BW 星 4.05 未持续饱和；AIBrix Pooled autoscaling 未落地 Issue 1260' }).svg();
}

/* ============================================================
 * 5.3 §5（afterHeading）— RDMA vs TCP fallback：TTFT 两个数量级（签名）
 * ============================================================ */
function rdmaTcpTtft() {
  const UID = 'c5k';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'RDMA vs TCP fallback：同样的 KV 字节，网络配置决定 TTFT 差两个数量级（~200–500×）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 300, h: 180, label: '三层配置（任一缺失 → 静默 fallback）' }));
  const layers = [
    ['l0', 80, 'RDMA 设备暴露', 'rdma/ib · SR-IOV VF · DRA dranet-rdma', 'proj'],
    ['l1', 124, 'GDR 可行性', 'peermem/BAR1/IOMMU/GPU-NIC 同 root（gpu 9.2）', 'cache'],
    ['l2', 168, '传输后端选择', 'UCX_TLS / NIXL backend（IB/RoCE/UCCL/EFA）', 'op'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 52, y, w: 268, h: 36, role, title, sub, titleSize: 9.5, subSize: 6.8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 2; i++) {
    body.push(edge(layers[i], layers[i + 1], { nodes, portFrom: layers[i].bottom, portTo: layers[i + 1].top, pulse: true, dur: 0.9, delay: i * 0.4, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(layers[i + 1].top[0], layers[i + 1].top[1], 0, 1));
  }

  body.push(cap(360, 56, '教学带宽账（8B 章脊 T=32768 · KV 4.295 GB）', { size: 9.5 }));
  body.push(cap(360, 85, 'RDMA GDR 50 GB/s', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="500" y="74" width="3" height="16" rx="1.5"/>`);
  body.push(cap(510, 86, 't_xfer = 85.9 ms', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(360, 117, 'TCP fallback 0.2 GB/s（教学）', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="500" y="106" width="180" height="16" rx="3"/>`);
  body.push(cap(500, 138, 't_xfer = 21.5 s → 比值 250×', { mono: true, size: 8.5 }));
  const disc = node({ id: 'disc', x: 360, y: 156, w: 324, h: 56, role: 'attn', title: '官方披露（Dynamo install docs，[C]）', sub: 'RDMA TTFT ~200–500 ms vs TCP ~98 s（196–490×）', titleSize: 10.5, subSize: 8 });
  nodes.push(disc); body.push(disc.svg);
  body.push(cap(360, 232, '机制：GDR NIC 直访 HBM 免 host bounce；TCP 走内核协议栈 + host 中转，', { size: 8.5 }));
  body.push(cap(360, 246, '有效带宽可低至 0.1 GB/s 级 —— 带宽差两数量级折成 TTFT 差两数量级', { size: 8.5 }));

  body.push(cap(36, 280, 'NVLink 不能跨 Pod 边界 —— 跨机 KV 只能 RDMA/TCP；NIXL side-channel TCP 5600 / SGLang bootstrap 8998 是控制面小字节，无妨', { size: 9.5 }));
  body.push(cap(36, 298, '控制面 TCP 无妨，数据面必须 RDMA（recap inference 8.3 §3 控制/数据分离原则）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 316, '坑：「PD 部署成功 ≠ KV 走 RDMA」—— device plugin 没装 / GDR 没配对 → NIXL/UCX 静默 fallback TCP，功能正常但 TTFT 暴涨、SLO 全违约', { size: 9.5 }));
  body.push(cap(36, 334, '规避：部署后核 KV 路径（UCX_TLS/NIXL backend 日志 + 带宽实测）；rdma/ib 资源请求与 GDR 前提进部署 checklist', { size: 9.5 }));
  body.push(cap(36, 352, '多机 PD 拓扑放置：P/D 对尽量同拓扑域（Kueue TAS / Volcano network-topology plugin / LWS exclusive topology，recap 2.3）', { size: 9.5 }));
  body.push(cap(36, 370, '跨 rail 多跳降有效带宽（recap gpu 10.1 rail-optimized）；GKE DRANET RoCE 支持 hairpin + cross-rail；gang 底座同时承载拓扑约束', { size: 9.5 }));
  body.push(cap(36, 388, '披露 98 s 对应更大 KV/更慢 TCP 的特定场景，不反推精确几何只引量级；教学 250× 与披露 ~200–500× 同量级', { size: 9 }));

  return scene(720, 404, body, { label: 'RDMA 对 TCP fallback 的 TTFT 两个数量级差：KV 走 RDMA GDR 须三层配置 RDMA 设备暴露 rdma ib SR-IOV DRA、GDR 可行性 peermem BAR1 IOMMU 同 root、传输后端 UCX_TLS NIXL，任一缺失静默 fallback TCP；教学 8B KV 4.295 GB 在 RDMA 50 GB/s 下 85.9 毫秒，TCP 0.2 GB/s 下 21.5 秒比值 250 倍；官方披露 RDMA TTFT 200 到 500 毫秒对 TCP 约 98 秒即 196 到 490 倍；NVLink 不跨 Pod，控制面 TCP 无妨数据面必须 RDMA' }).svg();
}

/* ============================================================
 * 5.4 §5（block 0）— 多模型放置：全副本 vs 共享基座 + LoRA（签名）
 * ============================================================ */
function sharedBase() {
  const UID = 'c5l';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '多模型放置（n_model=100 · 8B 章脊）：全副本 vs 共享基座 + LoRA —— 一份 base 服务全部 adapter', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 648, h: 100, label: '全模型副本 M_full = n_model × W_base' }));
  [['GPU0', 52], ['GPU1', 156], ['GPU2', 260], ['GPU98', 408], ['GPU99', 512]].forEach(([t, x]) => {
    body.push(`<g class="dia-node dia-node-attn"><rect x="${x}" y="80" width="96" height="36" rx="6"/></g>`);
    body.push(cap(x + 48, 95, t, { mono: true, size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 48, 108, 'base 16.1 GB', { mono: true, size: 6.8, anchor: 'middle' }));
  });
  body.push(cap(372, 102, '……', { size: 14, anchor: 'middle' }));
  body.push(cap(624, 102, '×100', { mono: true, size: 9 }));
  body.push(cap(52, 136, '100 份 base = 1610 GB 常驻（每模型独立一份权重）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 164, w: 648, h: 130, label: '共享基座 + LoRA M_share = W_base + n_model × W_adp' }));
  const gpu0 = node({ id: 'gpu0', x: 52, y: 196, w: 200, h: 52, role: 'norm', title: 'GPU0：base 16.1 GB', sub: '+ 热 adapter × n_hot（SGMV）', titleSize: 10.5, subSize: 8 });
  nodes.push(gpu0); body.push(gpu0.svg);
  body.push(cap(280, 199, 'adapter 池（主存常驻 · LRU 按需换入 · pin_lora 钉住）', { size: 8.5 }));
  [['adp0', 280], ['adp1', 368], ['adp2', 456], ['adp99', 568]].forEach(([t, x]) => {
    body.push(`<g class="dia-node dia-node-cache"><rect x="${x}" y="204" width="80" height="30" rx="6"/></g>`);
    body.push(cap(x + 40, 217, t, { mono: true, size: 8, anchor: 'middle' }));
    body.push(cap(x + 40, 228, '90.2 MB', { mono: true, size: 6.5, anchor: 'middle' }));
  });
  body.push(cap(544, 222, '…', { size: 12, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M252 222 H280"/>`);
  body.push(pathPulse('M252 222 H280', { dur: 0.9, delay: 0.4, r: 3.2 }));
  body.push(cap(52, 268, '1 份 base + 100 adapter = 25.1 GB（全驻留）= 全副本的 1.56%', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 284, '请求路由：model name → 共享 base；adapter 标识 → 已驻留 Pod（affinity，§4）', { size: 8.5 }));

  body.push(cap(36, 310, '命题 1（式 1）：M_share/M_full = 1/n_model + W_adp/W_base = 0.01 + 0.0056 = 0.0156 → 节省 98.4%', { size: 9.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="322" width="600" height="16" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="36" y="322" width="9.4" height="16" rx="3"/>`);
  body.push(cap(644, 334, '1.56%', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 354, 'n_model=10 → 10.56% · n_model=1000 → 0.66% · 节省天花板 1 − W_adp/W_base = 99.44%', { mono: true, size: 9 }));

  body.push(cap(36, 376, '成本账（教学 c_GPU=2 USD/GPU-h · 730 h/月）：权重常驻 100 GPU → 1 GPU，146000 → 1460 USD/月', { size: 9.5 }));
  body.push(cap(36, 394, '边界反例：不同基座无法共享（式 1 不适用）；全模型微调 W_adp→W_base 比值→1/n_model+1，节省消失 —— 前提是同 base + 低秩增量', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 412, '口径注：权重常驻显存账，忽略 KV/激活；实际 GPU 数还受吞吐容量约束（按 SLO 配副本，recap 9.1）', { size: 9.5 }));
  body.push(cap(36, 430, 'n_hot=1000 → 90.2 GB 超 H100 80 GB：大 n_model 必然主存常驻 + LRU 换入；prefix cache 按 adapter 分区（extra keys 含 lora）', { size: 9.5 }));
  body.push(cap(36, 448, '集群接口：LoraAdapter CRD（production-stack）/ ModelAdapter CRD + sidecar load-unload（AIBrix）/ ModelClaim sleep-wake', { size: 9.5 }));

  return scene(720, 464, body, { label: '多模型放置全副本对共享基座加 LoRA：n_model 等于 100 时全副本每模型独立一份 base 16.1 GB 共 1610 GB 常驻；共享基座一份 base 16.1 GB 加热 adapter 池主存常驻 LRU 按需换入，1 份 base 加 100 adapter 等于 25.1 GB 为全副本 1.56%；命题 1 显存比等于 1 除 n_model 加 W_adp 除 W_base，节省 98.4%，天花板 99.44%；成本权重常驻 100 GPU 降到 1 GPU，146000 降到 1460 USD 每月；前提同 base 加低秩增量' }).svg();
}

/* ============================================================
 * 5.4 §6（afterHeading）— 存储带宽账：t_load=W/BW_eff，官方 ~14×（签名）
 * ============================================================ */
function storageBw() {
  const UID = 'c5m';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '模型加载带宽账（式 2）：t_load = W/BW_eff —— BW_eff 是存储路径各跳瓶颈，存储编排的全部设计就是抬它', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, 'Dynamo fast-model-loading 披露反推（554 GiB/TP16 · W = 554×2³⁰ = 5.949×10¹¹ B，[C]）', { size: 9.5 }));
  body.push(cap(150, 81, 'default loader', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="160" y="70" width="274" height="16" rx="3"/>`);
  body.push(cap(442, 82, '~76 min（4560 s）→ BW_eff ≈ 130 MB/s', { mono: true, size: 8.5 }));
  body.push(cap(150, 111, 'streamer+Lustre', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="160" y="100" width="18" height="16" rx="3"/>`);
  body.push(cap(186, 112, '~5 min（300 s）→ BW_eff ≈ 2.0 GB/s', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(160, 132, '提升官方 ~14×（逐字「~76 min to ~5 min (~14×)」；精确 4575/318 = 14.4×；76/5 = 15.2 是整数除法派生比、非披露倍数）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(160, 148, 'default 反推 ~130 MB/s 与披露 ~124 MB/s 同量级；fast ~2.0 GB/s 与披露 stripe1 读 ~2.0 GB/s 同量级', { size: 8.5 }));

  const routes = [
    ['r0', 36, '缓存命中路线', 'LocalModelCache NVMe 预拉 / Modelcar OCI IfNotPresent', 'norm'],
    ['r1', 252, '抬远端带宽路线', 'runai_streamer 并行拉 + Lustre striping 多 OST', 'proj'],
    ['r2', 468, 'P2P 直传路线', 'ModelExpress seed HF download + receiver HBM pull', 'cache'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 170, w: 200, h: 64, role, title, sub, titleSize: 10.5, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(routes[0], routes[1], { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'r1' }));
  body.push(arrowHead(routes[1].left[0], routes[1].left[1], 1, 0));
  body.push(edge(routes[1], routes[2], { nodes, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'r2' }));
  body.push(arrowHead(routes[2].left[0], routes[2].left[1], 1, 0));
  body.push(cap(36, 252, '共同结构：把权重从远端慢存储提前搬到近端快存储（node NVMe/邻居 HBM），加载走快路径 —— 三条路线抬的都是 BW_eff', { size: 9 }));

  body.push(cap(36, 274, 'I/O 块大小与 stripe 旋钮（dd 读）：128 KiB ~228 MB/s · 1 MiB ~854 MB/s · 16 MiB ~1.6 GB/s；stripe1 ~2.0 vs stripe4 ~6.4 GB/s', { size: 9 }));
  body.push(cap(36, 292, '块越大、stripe 越多有效带宽越高；stripe4 ~6.4 GB/s 估 ~1.5 min，实际 ~5 min 含 streamer 并行度/网络/H2D 开销', { size: 9 }));

  body.push(cap(36, 316, '缓存容量规划：node NVMe 装不下全部模型 —— 热模型常驻节点缓存（命中走快路径），冷模型按需远端拉（striping 抬带宽）', { size: 9.5 }));
  body.push(cap(36, 334, '命中率与加载带宽是同一笔账两面：命中率高 → 多数走本地 NVMe；低 → 多数走远端须 streamer/striping', { size: 9.5 }));
  body.push(cap(36, 352, '多模型集群三者并用：共享 base 走本地缓存（一份权重多 adapter 复用 §5）· 大模型增量走 striping · 弹性扩容走 P2P', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 370, '口径注：本节是存储路径带宽账（加载一段），非端到端冷启动账（调度/镜像/初始化/预热分解归 5.2）；两章同源不重推', { size: 9.5 }));

  return scene(720, 386, body, { label: '模型加载带宽账 t_load 等于 W 除 BW_eff，BW_eff 取存储路径各跳瓶颈；Dynamo fast-model-loading 554 GiB 即 5.949 乘 10 的 11 次方字节，default loader 约 76 分反推约 130 MB/s，runai_streamer 加 Lustre striping 约 5 分反推约 2.0 GB/s，官方披露约 14 倍，精确 4575 除 318 等于 14.4 倍，76 除 5 等于 15.2 是整数除法派生比非披露倍数；存储编排三路线缓存命中、抬远端带宽、P2P HBM 直传都抬 BW_eff' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 3\. /,
    title: '双轨 CRD：LLMISVC（v1alpha2）router 声明自动建 Gateway+HTTPRoute+InferencePool+EPP',
    svg: dualTrackCrd,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/01-kserve-inferenceservice',
    afterHeading: /^## 6\. /,
    title: 'canary SLO 线性账：weight 比例非百分比，w_max≈5.26%（9:1 撞穿 0.2% 预算）',
    svg: canarySlo,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 4\. /,
    title: 'KEDA 0↔1 / HPA 1↔N：activation 优先 + SLO-aware 控制律（hysteresis 0.55/0.40 · credit c=r/n_inst）',
    svg: kedaHpaWiring,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 5\. /,
    title: 'scale-to-zero break-even：I*=t_cold+P/(u_P·n)，SLO 罚主导（P=1→1860 s · 可行对 Δ=0.74 USD/h）',
    svg: breakEven,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/02-serving-autoscaling-elasticity',
    afterHeading: /^## 6\. /,
    title: '冷启动四段分解 + 官方口径：Pod Snapshot 三段 277.3 s（image pull 4.0 窗口前）· Dynamo ~14×',
    svg: coldStartDecomp,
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
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    afterHeading: /^## 2\. /,
    title: 'PD 四形态对照：DisaggregatedSet / llm-d 单池+role / Dynamo DGD enum / AIBrix StormService',
    svg: pdFourForms,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/03-pd-disaggregation-deployment',
    replacesBlock: 0,
    title: 'DisaggregatedSet（KEP-766）：role→子 LWS + RoleScaler /scale + ratio-preserving lockstep',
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
    slug: '05-serving-platform/04-production-stack-multi-model',
    replacesBlock: 0,
    title: '多模型共享基座：M_share/M_full=1/n_model+W_adp/W_base，n_model=100→1.56%（节省 98.4%）',
    svg: sharedBase,
  },
  {
    dim: 'cluster',
    slug: '05-serving-platform/04-production-stack-multi-model',
    afterHeading: /^## 6\. /,
    title: '存储带宽账：554 GiB 76→5 min 反推 130 MB/s→2.0 GB/s（官方 ~14×，15.2 为派生比）',
    svg: storageBw,
  },
];