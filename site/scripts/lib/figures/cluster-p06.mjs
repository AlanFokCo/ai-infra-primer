// cluster P6（06-ai-gateway）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p03.mjs（纸面手稿 + 朱砂印章红）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W3 章 fix 闭环后产图）：caption 与章正文同步——
// GIE 本体只 API/协议/conformance，lwepp 仅 round-robin 参考（非生产），生产 scoring 在 llm-d-router /
// InferenceModel 已移除 → llm-d InferenceObjective（llm-d.ai/v1）/ 毛增量比 42.9× vs 净比 41.9 两口径勿混 /
// 临界热份额 f*=0.175（保留策略 stipulated 留多数派非严格 LRU，h=0.8 依赖此 stipulation；load gate 按实例教学简化）/
// Agent Router（原 Envoy AI Gateway，2026-09-10 入 AAIF 更名，CRD/API group/CLI 不改名）token 响应完成后计费 /
// 成本平摊为归属的 3.3/0.84 倍（chatbot 补贴 agent）/ bytes 口径 κL=128 KiB/token（6.1/6.2）、GB/s=10⁹ B/s。
// census（无语言围栏 0 计）：P6 三章结构图均在 ```text 带语言围栏（6.1 §3 EPP 流 / 6.2 §1 两层 / §7 PD 两阶段 /
//   6.3 §3 两级排队）→ 管线逐字保留（非 census 块），签名图全走 afterHeading；yaml 教学配置带语言豁免。
// 签名插入：6.1 §3 ext_proc / §4 Filter-Score-Pick / §5 决策延迟 / §6 命中放大；
//           6.2 §1 两层调度 / §3 临界热份额 / §4 session 复用 / §7 PD 两阶段；6.3 §2 token bucket / §3 两级排队 / §4 DRF / §6 成本归属。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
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
 * 6.1 §3（afterHeading）— EPP ext_proc 外挂决策点（签名）
 * ============================================================ */
function eppExtProc() {
  const UID = 'c6a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'EPP 经 ext_proc 外挂决策：支持 ext_proc + Gateway API 的网关都能成 Inference Gateway，不改代理路由代码', { size: 12, color: 'var(--ink-soft)' }));

  const cl = node({ id: 'cl', x: 36, y: 120, w: 110, h: 52, role: 'data', title: 'Client', sub: 'HTTP 请求', titleSize: 12, subSize: 8 });
  const gw = node({ id: 'gw', x: 220, y: 120, w: 180, h: 52, role: 'proj', title: 'Gateway', sub: 'Envoy / Istio / agentgateway', titleSize: 12, subSize: 8 });
  const epp = node({ id: 'epp', x: 480, y: 60, w: 200, h: 64, role: 'attn', title: 'EPP（Endpoint Picker）', sub: 'Filter → Score → Pick', titleSize: 11, subSize: 8 });
  const pod = node({ id: 'pod', x: 480, y: 220, w: 200, h: 56, role: 'norm', title: 'vLLM pod（选中实例）', sub: 'podIP:port', titleSize: 11, subSize: 8 });
  nodes.push(cl, gw, epp, pod); body.push(cl.svg, gw.svg, epp.svg, pod.svg);

  body.push(edge(cl, gw, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'cg' }));
  body.push(arrowHead(gw.left[0], gw.left[1], 1, 0));
  body.push(cap(170, 112, 'HTTP', { mono: true, size: 8, anchor: 'middle' }));
  // gateway → EPP（请求 headers/body）
  body.push(`<path class="dia-edge" d="M310 120 C360 90 420 80 480 88"/>`);
  body.push(arrowHead(480, 88, 1, 0.1));
  body.push(pathPulse('M310 120 C360 90 420 80 480 88', { dur: 1.4, delay: 0.3 }));
  body.push(cap(395, 72, 'ext_proc gRPC 双向流', { size: 8, anchor: 'middle' }));
  body.push(cap(395, 84, '请求 headers/body（+subset）', { size: 7.5, anchor: 'middle' }));
  // EPP → gateway（选中 endpoint）
  body.push(`<path class="dia-edge" d="M480 112 C430 140 420 146 400 146"/>`);
  body.push(arrowHead(400, 146, -1, 0));
  body.push(pathPulse('M480 112 C430 140 420 146 400 146', { dur: 1.4, delay: 0.8 }));
  body.push(cap(405, 158, 'x-gateway-destination-endpoint', { mono: true, size: 7 }));
  body.push(cap(405, 170, 'header+metadata 须一致（否则 503/429）', { size: 7, color: 'var(--seal-deep)' }));
  // gateway → pod（转发）
  body.push(`<path class="dia-edge strong" d="M310 172 C360 220 420 248 480 248"/>`);
  body.push(arrowHead(480, 248, 1, 0));
  body.push(pathPulse('M310 172 C360 220 420 248 480 248', { dur: 1.2, delay: 1.2 }));
  body.push(cap(380, 262, '转发 podIP:port', { size: 8, anchor: 'middle' }));
  // pod → EPP（metrics 拉取）
  body.push(`<path class="dia-edge dash" d="M580 220 V124"/>`);
  body.push(arrowHead(580, 124, 0, -1));
  body.push(pathPulse('M580 220 V124', { dur: 1.6, delay: 1.5 }));
  body.push(cap(590, 176, 'metrics 拉取', { size: 8 }));
  body.push(cap(590, 190, 'KV util/queue/', { size: 7.5 }));
  body.push(cap(590, 202, 'prefix events', { size: 7.5 }));
  body.push(cap(36, 200, 'HTTPRoute backendRef', { size: 8 }));
  body.push(cap(36, 212, '= InferencePool（非 Service）', { size: 8 }));

  body.push(cap(36, 280, '口径纠正（最大漂移）：GIE 本体只定义 API/协议/conformance；lwepp 仅 round-robin 参考实现（非生产）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 298, '生产 prefix-cache/KV/queue-depth scoring 插件在 llm-d-router；lwepp 只用于 conformance 验证与协议调试', { size: 9.5 }));
  body.push(cap(36, 316, '协议：subset 空/无合格 endpoint → 503；header 与 dynamic_metadata 不一致 → 503/429；fallback 单个重试备选', { size: 9.5 }));
  body.push(cap(36, 334, 'llm-d-router ext_proc body mode 仅 FULL_DUPLEX_STREAMED（流式 body 是前缀解析前提）；共享所有权禁 ownerReferences 独占', { size: 9.5 }));
  body.push(cap(36, 352, 'InferenceModel 已移除（v1.6.2 tree 无）→ 模型级 priority/criticality 由 llm-d InferenceObjective（llm-d.ai/v1）承接', { size: 9.5 }));
  body.push(cap(36, 370, 'InferencePool v1 GA（since v1.0.0=2025-09-09）：selector 同 namespace · targetPorts 1-8 每端口独立 endpoint', { size: 9.5 }));
  body.push(cap(36, 388, 'endpointPickerRef v1.5.0 起 optional · failureMode 默认 FailClose；Shadow Service / 直接 track 两种 endpoints 集成', { size: 9.5 }));

  return scene(720, 404, body, { label: 'EPP 经 Envoy ext_proc gRPC 双向流外挂决策：Client HTTP 到 Gateway，HTTPRoute backendRef 指向 InferencePool，网关把请求 headers body 发 EPP，EPP 经 Filter Score Pick 返回 x-gateway-destination-endpoint，header 与 dynamic_metadata 须一致否则 503 429，网关转发 podIP port 到选中 vLLM pod，EPP 拉取 pod 的 KV util queue prefix events 指标；GIE 本体只 API 协议 conformance，lwepp 仅 round-robin 参考，生产 scoring 在 llm-d-router，InferenceModel 移除由 InferenceObjective 承接' }).svg();
}

/* ============================================================
 * 6.1 §4（afterHeading）— Filter→Score→Pick + scoring 反转（签名）
 * ============================================================ */
function filterScorePick() {
  const UID = 'c6b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Filter → Score → Pick：硬约束剔除 → 软偏好打分 → 选择 —— 亲和是可被负载压倒的软偏好，非硬 stickiness', { size: 12, color: 'var(--ink-soft)' }));

  const stages = [
    ['fl', 36, 'Filter（硬约束）', 'TTFT load gate 破 stickiness · PD role', 'attn'],
    ['sc', 260, 'Score（软偏好）', '[0,1] 各维打分加权求和', 'proj'],
    ['pk', 484, 'Pick（选择）', 'max-score 默认 / weighted-random lottery', 'norm'],
  ].map(([id, x, title, sub, role]) => {
    const n = node({ id, x, y: 48, w: 200, h: 64, role, title, sub, titleSize: 11, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(stages[0], stages[1], { nodes, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 's1' }));
  body.push(arrowHead(stages[1].left[0], stages[1].left[1], 1, 0));
  body.push(edge(stages[1], stages[2], { nodes, pulse: true, dur: 1.0, delay: 0.4, uid: UID, eid: 's2' }));
  body.push(arrowHead(stages[2].left[0], stages[2].left[1], 1, 0));
  body.push(cap(36, 132, 'ProfileHandler 编排多 SchedulerProfile；scorer：prefix/kv/queue/latency/lora-affinity/session/token-load/no-hit-lru…', { size: 8.5 }));

  body.push(cap(36, 156, '加权 scoring 数值例（教学权重 w_prefix=0.5 / w_kv=0.3 / w_queue=0.2 · D_max=16 · T_in=4096 · T_hit=3072）', { size: 9 }));
  // 场景一
  body.push(zone({ x: 36, y: 172, w: 316, h: 150, label: '场景一：A cache-hot 重载 vs B cache-cold 轻载' }));
  body.push(cap(52, 210, '实例 A：s_prefix=0.75 · u_KV=0.9 · D=8', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="52" y="218" width="150" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="205" y="218" width="12" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="220" y="218" width="40" height="18" rx="3"/>`);
  body.push(cap(268, 231, '0.505', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(52, 250, '实例 B：s_prefix=0 · u_KV=0.3 · D=0', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="52" y="258" width="84" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="139" y="258" width="80" height="18" rx="3"/>`);
  body.push(cap(227, 271, '0.410', { mono: true, size: 9 }));
  body.push(cap(52, 296, 'A 胜（0.505 > 0.410）：命中偏好压过负载差', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 310, 's_prefix=T_hit/T_in · s_kv=1−u_KV · s_queue=1−D/D_max', { size: 7.5 }));
  // 场景二
  body.push(zone({ x: 368, y: 172, w: 316, h: 150, tone: 'seal', label: '场景二：A 负载升到 u_KV=0.95 · D=16' }));
  body.push(cap(384, 210, '实例 A（过载）：0.375+0.015+0', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="384" y="218" width="150" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="537" y="218" width="6" height="18" rx="3"/>`);
  body.push(cap(551, 231, '0.390', { mono: true, size: 9 }));
  body.push(cap(384, 250, '实例 B（不变）', { size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="384" y="258" width="84" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="471" y="258" width="80" height="18" rx="3"/>`);
  body.push(cap(559, 271, '0.410', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 296, 'B 胜（0.390 < 0.410）：负载项压倒亲和', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 310, '= inference 8.4 命题 1（cache-hot 不保证选中）', { size: 7.5 }));
  body.push(cap(36, 338, '条段：prefix（seal）/ kv（warm）/ queue（soft）—— score 越高越好（≠ Dynamo cost 越低越好，block 当量 vs 归一化，原理同）', { size: 8.5 }));

  body.push(cap(36, 360, '前缀索引两套：approx（字符≈token · 64-token block · rolling hash 本地 LRU · 无外部依赖 · 不知引擎驱逐）', { size: 9 }));
  body.push(cap(36, 378, 'precise（真 token · token-producer → vLLM render endpoint · KVEvents ZMQ → 全局 Indexer · speculative indexing 补盲区）', { size: 9 }));
  body.push(cap(36, 396, 'Indexer tier-aware（HBM/DRAM/NVMe/shared）+ multimodal content hash —— 命中含低层缓存信用（8.4 overlap_credit 网关侧对应）', { size: 9 }));
  body.push(cap(36, 414, 'Filter 阶段 load gate 直接剔除过载热实例（不必等 Score 反转）；Latency Predictor xgboost sidecar 预测 TTFT/TPOT（18 vCPU/24 GiB）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 432, 'sheddable（priority<0）无 server 满足 SLO → admission 拒绝；priority≥0 fallback 最小 SLO deficit —— 决策层不是免费的', { size: 9 }));

  return scene(720, 448, body, { label: 'Filter Score Pick 三段流水线：Filter 硬约束剔除不合格候选含 prefix-cache-affinity-filter 的 TTFT load gate，Score 软偏好各维 0 到 1 打分加权求和，Pick 从打分候选选 max-score 默认或 weighted-random；教学权重 0.5 0.3 0.2 下实例 A cache-hot 重载得 0.505 胜 B 0.410，A 负载升到 u_KV 0.95 D 16 得 0.390 则 B 胜，亲和是可被负载压倒的软偏好；前缀索引 approx 本地 LRU 对 precise KVEvents 全局 Indexer' }).svg();
}

/* ============================================================
 * 6.1 §5（afterHeading）— 路由决策延迟账：T_be=66 token（签名）
 * ============================================================ */
function decisionLatency() {
  const UID = 'c6c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '路由决策延迟账：t_epp 值多少 token 的命中 —— break-even 命中长度 T_be = t_epp·C_P（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  const t1 = node({ id: 't1', x: 36, y: 48, w: 150, h: 48, role: 'op', title: 't_hop = 1 ms', sub: 'gateway↔EPP gRPC 往返', mono: true, titleSize: 10.5, subSize: 7.5 });
  const t2 = node({ id: 't2', x: 202, y: 48, w: 180, h: 48, role: 'proj', title: '解析+index+scoring 1 ms', sub: '8 候选 · approx rolling hash+LRU', titleSize: 9.5, subSize: 7 });
  const t3 = node({ id: 't3', x: 398, y: 48, w: 150, h: 48, role: 'attn', title: 't_epp = 2 ms', sub: '教学假设（非实测）', mono: true, titleSize: 10.5, subSize: 7.5 });
  nodes.push(t1, t2, t3); body.push(t1.svg, t2.svg, t3.svg);
  body.push(edge(t1, t2, { nodes, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 't1' }));
  body.push(arrowHead(t2.left[0], t2.left[1], 1, 0));
  body.push(edge(t2, t3, { nodes, pulse: true, dur: 1.0, delay: 0.4, uid: UID, eid: 't2' }));
  body.push(arrowHead(t3.left[0], t3.left[1], 1, 0));
  body.push(cap(564, 72, 'precise 模式 + 跨 AZ', { size: 8 }));
  body.push(cap(564, 86, '→ t_epp 5 ms', { mono: true, size: 8 }));

  body.push(cap(36, 124, 'T_be = t_epp·F_eff/(2N) = 0.002×32983 ≈ 66 token（C_P=32,983 token/s）', { mono: true, size: 9.5 }));
  // T_hit 数轴 0..3200 → x120..660
  body.push(`<line class="dia-edge strong" x1="120" y1="160" x2="660" y2="160"/>`);
  body.push(`<rect class="dia-mx-hot" x="120" y="153" width="11" height="14" rx="2"/>`);
  body.push(cap(131, 148, 'T_be≈66', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(400, 148, 'T_hit > T_be → 净收益为正（节省 > 开销）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(120, 180, '0', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(638, 180, '章脊 3072', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(638, 194, '= 46.6× T_be', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(300, 180, 't_epp 5 ms → T_be≈165（仍 ≪ 多轮历史）', { size: 8, anchor: 'middle' }));
  body.push(pathPulse('M120 160 H660', { dur: 2.4, delay: 0.6 }));

  body.push(cap(36, 220, '两笔收益（章脊请求 T_in=4096 · T_hit=3072 · F_eff=494.75 TFLOPS）：', { size: 9.5 }));
  body.push(cap(150, 249, '命中节省', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="160" y="238" width="196" height="16" rx="3"/>`);
  body.push(cap(364, 250, '98.14 ms（48.55 TFLOP：线性 93.14 + attn 5.0）', { mono: true, size: 8.5 }));
  body.push(cap(150, 279, '队列避免', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="160" y="268" width="497" height="16" rx="3"/>`);
  body.push(cap(160, 296, 't_drain = D_tok/C_P = 8192/32983 ≈ 248.4 ms = 124× t_epp（上界，chunked prefill 可更低）', { mono: true, size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="160" y="302" width="4" height="12" rx="2"/>`);
  body.push(cap(172, 312, '− t_epp 2 ms → 净收益恒正（命中放大 85.87 + 队列 0–248 − 2）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 336, '全量 prefill 65.84 TFLOP ≈ 133.07 ms，节省比例 73.75%（与 inference 2.2 §4 一致；该章理想口径 49 ms，本章 50% 有效口径翻倍、比例不变）', { size: 9 }));
  body.push(cap(36, 354, '短上下文极限 L·d_model·T_in ≪ N（5.4×10⁸ ≪ 7.5×10⁹）→ 节省≈线性项 T_hit/C_P；attention 项非负使式 (2) 为保守上界（实际 break-even 更低）', { size: 9 }));
  body.push(cap(36, 372, '边界反例：T_hit < 66 且各实例负载同质（无队列差）→ 净收益非正（仅 T_hit=0 时节省为零），t_epp 纯亏', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, '这解释同质短请求 workload 下 lwepp round-robin 未必差：智能路由收益来自局部性与负载的不对称，不对称为零时决策开销白花', { size: 9 }));
  body.push(cap(36, 408, '量级参照：Latency Predictor pod 18 vCPU/24 GiB 官方披露 —— 决策层计算成本真实存在；precise 另加 token-producer 调用与 ZMQ 处理', { size: 9 }));

  return scene(720, 424, body, { label: '路由决策延迟账：t_epp 等于 t_hop 1 毫秒加解析 index scoring 1 毫秒共 2 毫秒教学假设；命题 1 break-even 命中长度 T_be 等于 t_epp 乘 C_P 等于 0.002 乘 32983 约 66 token，章脊 3072 命中是 46.6 倍；命中节省 98.14 毫秒对应 48.55 TFLOP，队列避免 t_drain 等于 8192 除 32983 约 248.4 毫秒是 t_epp 的 124 倍；边界反例 T_hit 小于 66 且负载同质净收益非正，智能路由收益来自局部性与负载不对称' }).svg();
}

/* ============================================================
 * 6.1 §6（afterHeading）— 网关级命中放大：85.87 ms（签名）
 * ============================================================ */
function hitAmplification() {
  const UID = 'c6d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '网关级命中放大（命题 2）：增量 = (1 − k/n_inst)·Δt_hit —— 路由价值来自局部性不对称', { size: 12, color: 'var(--ink-soft)' }));

  for (let i = 0; i < 8; i++) {
    const x = 36 + i * 82;
    const hot = i === 0;
    body.push(`<g class="dia-node dia-node-${hot ? 'attn' : 'plain'}"><rect x="${x}" y="56" width="72" height="36" rx="6"/></g>`);
    body.push(cap(x + 36, 71, `inst${i}`, { mono: true, size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 36, 84, hot ? '持有前缀' : '冷', { size: 7, anchor: 'middle', color: hot ? 'var(--seal-deep)' : undefined }));
  }
  body.push(cap(36, 112, 'k=1 持有目标前缀（首条请求在某实例算出并缓存）· n_inst=8 · Δt_hit=98.14 ms', { size: 9 }));

  body.push(cap(36, 130, 'E[Δt_RR] = (k/n_inst)·Δt_hit = 98.14/8 = 12.27 ms（均匀放置落点概率 1/8）', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="142" width="49" height="16" rx="3"/>`);
  body.push(cap(93, 154, '12.27', { mono: true, size: 8.5 }));
  body.push(cap(36, 176, 'prefix-aware ≈ Δt_hit = 98.14 ms（落点概率 ≈1，驱逐与 load gate 除外）', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="36" y="188" width="393" height="16" rx="3"/>`);
  body.push(cap(437, 200, '98.14', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(`<path class="dia-edge strong" d="M85 212 V220 H429 V212" stroke="var(--seal)"/>`);
  body.push(cap(257, 236, '增量 85.87 ms · 减 t_epp 2 → 净 83.87 ms', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  const r1 = node({ id: 'r1', x: 36, y: 252, w: 316, h: 48, role: 'attn', title: '毛增量/开销 ≈ 42.9×（85.87/2）', sub: '净收益/开销 ≈ 41.9（83.87/2）—— 两口径勿混', mono: true, titleSize: 10.5, subSize: 8 });
  const r2 = node({ id: 'r2', x: 368, y: 252, w: 316, h: 48, role: 'norm', title: 'k = n_inst → 增量为零', sub: '共享存储/广播预热消除不对称 → 退化纯 LB', titleSize: 10.5, subSize: 8 });
  nodes.push(r1, r2); body.push(r1.svg, r2.svg);
  body.push(edge(r1, r2, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'r' }));
  body.push(arrowHead(r2.left[0], r2.left[1], 1, 0));

  body.push(cap(36, 320, '生产披露校准（厂商自报口径，不与教学算例混算）：GKE Inference Gateway + llm-d EPP TTFT −35%+ · prefix 命中率 35%→70%', { size: 9.5 }));
  body.push(cap(36, 338, 'IBM Research 3000 concurrent agents / 544 H100：~98% prefix hit · ~$0.11/M tokens（~11.5× cheaper）', { size: 9.5 }));
  body.push(cap(36, 356, 'Google TPU median TTFT −85%+ · throughput 2.4×（vs plain K8S Service）—— 厂商数字特定配置披露，非普适常数', { size: 9.5 }));
  body.push(cap(36, 374, '机制读法：命中率 35%→70% 翻倍与式 (4)「落点概率提升 → 期望节省提升」方向一致；幅度取决于 workload 局部性与实例数', { size: 9.5 }));
  body.push(cap(36, 392, '坑：亲和 ≠ 命中保证 —— approx 字符≈token 偏差、引擎 LRU 驱逐、EPP 本地 index 滞后都让「落点=命中」失效；命题 2 的 ≈1 是理想上界', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 410, '规避：precise index（KVEvents 全局）感知驱逐，SLO 预算留 miss 余量；与 8.4 命题 1 同原理两层（负载压倒亲和 / 状态漂移打破亲和）', { size: 9.5 }));
  body.push(cap(36, 428, '只计线性项口径增量 81.50 ms，结论不变；跨机取 KV 带宽账 recap inference 2.4/8.3（理想口径不含取 KV 与排队）', { size: 9 }));

  return scene(720, 444, body, { label: '网关级命中放大命题 2：目标前缀被 k 等于 1 个实例持有共 n_inst 等于 8，均匀放置期望节省 E Δt_RR 等于 k 除 n_inst 乘 Δt_hit 等于 98.14 除 8 得 12.27 毫秒，prefix-aware 落点概率约 1 期望约 98.14 毫秒，增量 1 减 k 除 n_inst 乘 Δt_hit 等于 85.87 毫秒，减 t_epp 2 净 83.87；毛增量比开销 42.9 倍净比 41.9 两口径勿混；k 等于 n_inst 增量为零路由价值来自局部性不对称；亲和不是命中保证' }).svg();
}

/* ============================================================
 * 6.2 §1（afterHeading）— 两层调度：网关选实例 / 引擎选 iteration（签名）
 * ============================================================ */
function twoLayerScheduling() {
  const UID = 'c6e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '两层调度：网关选实例（每请求一次），引擎选 iteration（continuous batching）—— 互补不重复', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 316, h: 180, label: '网关层（本章）' }));
  const g = node({ id: 'g', x: 52, y: 80, w: 284, h: 44, role: 'proj', title: '请求到达 → 路由策略选实例', sub: '一次性决策 · 失败可 retry', titleSize: 10.5, subSize: 8 });
  nodes.push(g); body.push(g.svg);
  body.push(cap(52, 148, '信号：prefix index / KV util / queue depth / session id', { size: 8.5 }));
  body.push(cap(52, 164, '决策频率：每请求一次（+retry）', { size: 8.5 }));
  body.push(cap(52, 180, '可见范围：跨实例 metrics（有 staleness）', { size: 8.5 }));
  body.push(cap(52, 200, 'herd：多副本同读「X 最闲」快照 → 涌向 X', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 214, '解药：top-k / power-of-two / weighted-random', { size: 8, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 368, y: 48, w: 316, h: 180, label: '引擎层（inference P4，recap 边界）' }));
  const e = node({ id: 'e', x: 384, y: 80, w: 284, h: 44, role: 'op', title: 'waiting queue → 每 iteration 组 batch', sub: '逐 iteration 连续决策 · 可抢占可重排', titleSize: 10, subSize: 7.5 });
  nodes.push(e); body.push(e.svg);
  body.push(cap(384, 148, '信号：本地块表 / 本地前缀树 / running batch / 抢占成本', { size: 8.5 }));
  body.push(cap(384, 164, '决策频率：每 iteration（continuous batching）', { size: 8.5 }));
  body.push(cap(384, 180, '可见范围：本实例完整状态', { size: 8.5 }));
  body.push(cap(384, 200, '4.1 Orca / 4.2 三队列+抢占 / 4.3 chunked prefill', { size: 8 }));
  body.push(cap(384, 214, '引擎内调度数学归这些章，本章不重推', { size: 8 }));

  body.push(edge(g, e, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'ge' }));
  body.push(arrowHead(e.left[0], e.left[1], 1, 0));
  body.push(cap(360, 94, '选中实例', { size: 7.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M526 228 V252 H194 V228"/>`);
  body.push(arrowHead(194, 228, 0, -1));
  body.push(pathPulse('M526 228 V252 H194 V228', { dur: 1.8, delay: 0.6 }));
  body.push(cap(360, 268, '引擎 metrics（num_requests_waiting / KV usage / prefix events）回传网关 = 第一层信号源', { size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 296, '两层 cache-aware 不重复：引擎 LPM 排「本实例等待队列谁先跑」（单机命中顺序），网关 prefix-aware 排「请求去哪台实例」（集群落点）', { size: 9.5 }));
  body.push(cap(36, 314, 'least-request 是引擎等待队列长度的跨实例代理信号 —— 网关看到的是 metrics 快照非 iteration 级实时状态（staleness 是便宜的代价）', { size: 9.5 }));
  body.push(cap(36, 332, '策略按信号分五类：无信号（轮转）/ 负载 / 局部性 / 会话 / SLO —— 名字随平台漂移（least-request vs queue-scorer），信号不变', { size: 9.5 }));
  body.push(cap(36, 350, '选型先问「我有什么信号、信号多新」，再问「叫什么」；随机化是 stale 信号下 herd 的标准解药（三平台各配一处）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 368, 'power-of-two：随机抽两候选选较轻者 —— 不保证全局最小，但避免所有网关副本同时涌向同一台「最小」实例', { size: 9.5 }));

  return scene(720, 384, body, { label: '两层调度：网关层请求到达路由策略选实例，每请求一次决策失败可 retry，信号是跨实例 prefix index KV util queue depth session id 有 staleness；引擎层 waiting queue 每 iteration 组 batch，continuous batching 可抢占可重排，信号是本实例完整状态；选中实例从网关到引擎，引擎 metrics 回传网关作第一层信号源；两层 cache-aware 不重复，引擎 LPM 排单机命中顺序网关 prefix-aware 排集群命中落点；随机化是 stale 信号 herd 的解药' }).svg();
}

/* ============================================================
 * 6.2 §3（afterHeading）— 临界热份额 f*=0.175 + 三策略权衡（签名）
 * ============================================================ */
function criticalHotShare() {
  const UID = 'c6f';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '命中率/负载权衡（命题 1）：临界热份额 f* = ρ_gate·μ_inst/λ —— f=0.8 > 0.175，纯亲和必然过载', { size: 12, color: 'var(--ink-soft)' }));

  // 左：ρ_hot vs f（f 0..1 → x120..400；ρ 0..3.5 → y240..60）
  body.push(cap(36, 52, 'ρ_hot = f·λ/μ_inst（式 1，对 f 线性）', { mono: true, size: 9 }));
  body.push(`<line class="dia-edge strong" x1="120" y1="240" x2="400" y2="240"/>`);
  body.push(`<line class="dia-edge" x1="120" y1="240" x2="120" y2="60"/>`);
  body.push(`<path class="dia-edge strong" d="M120 240 L365 60"/>`);
  body.push(pathPulse('M120 240 L365 60', { dur: 2.2, delay: 0.4 }));
  body.push(`<line class="dia-edge dash" x1="120" y1="204" x2="400" y2="204" stroke="var(--seal)"/>`);
  body.push(cap(398, 216, 'ρ_gate=0.7', { mono: true, size: 7.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge dash" x1="169" y1="204" x2="169" y2="240" stroke="var(--seal)"/>`);
  body.push(cap(169, 254, 'f*=0.175', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="344" cy="75.4" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(340, 68, 'f=0.8 → ρ=3.2', { mono: true, size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(cap(344, 56, '≥1 不稳定', { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(150, 270, 'f=0.1→0.4 安全', { size: 7.5 }));
  [[0, 120], [0.5, 260], [1.0, 400]].forEach(([f, x]) => body.push(cap(x, 252, String(f), { mono: true, size: 7, anchor: 'middle' })));
  [[1, 188.6], [2, 137], [3, 85.7]].forEach(([r, y]) => body.push(cap(114, y + 3, String(r), { mono: true, size: 7, anchor: 'end' })));
  body.push(cap(120, 286, 'λ=40 req/s · μ_inst=10 req/s（SLO 容量教学口径）', { size: 8 }));

  // 右：三策略稳态表
  body.push(zone({ x: 430, y: 48, w: 254, h: 230, label: '三策略稳态（教学模型）' }));
  body.push(cap(446, 80, '策略 / h / ρ_max / KV 份数', { size: 8, weight: '650' }));
  body.push(cap(446, 100, 'round-robin', { size: 8.5 }));
  body.push(cap(446, 114, 'h=0.8 · ρ_max=0.5 · 8 份 3 GiB', { mono: true, size: 8 }));
  body.push(cap(446, 140, '纯亲和（P→1,Q→2）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(446, 154, 'h=1.0 · ρ_max=3.2 · 2 份 768 MiB', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(446, 180, 'gated 亲和（ρ_gate=0.7）', { size: 8.5 }));
  body.push(cap(446, 194, 'h=1.0 · ρ_max=0.8 · 8 份(7P+1Q) 3 GiB', { mono: true, size: 8 }));
  body.push(cap(446, 220, 'spill 25/32 ≈ 78.1% → 去重收益归零', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(446, 236, 'V_prefix=3072×128 KiB=384 MiB', { mono: true, size: 7.5 }));
  body.push(cap(446, 252, 'gate 买负载安全，不是容量去重', { size: 8 }));
  body.push(cap(446, 266, 'f 越大去重越被 spill 吃掉', { size: 8 }));

  const d1 = node({ id: 'd1', x: 36, y: 300, w: 316, h: 48, role: 'norm', title: 'f ≤ f* → 纯亲和', sub: '全命中 + 去重 + 安全（f=0.1 → ρ=0.4）', titleSize: 11, subSize: 8 });
  const d2 = node({ id: 'd2', x: 368, y: 300, w: 316, h: 48, role: 'attn', title: 'f > f* → gated/spill 或 RR', sub: '保命中封顶负载放弃去重 / 接受 Q 类 miss', titleSize: 11, subSize: 8 });
  nodes.push(d1, d2); body.push(d1.svg, d2.svg);
  body.push(edge(d1, d2, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'd' }));
  body.push(arrowHead(d2.left[0], d2.left[1], 1, 0));
  body.push(cap(36, 368, '第三条路：共享存储让任何实例命中任何前缀（DeepInfer 3FS）—— 以取回带宽为代价同时保命中与负载，选型不是「共享存储一定好」', { size: 9 }));

  body.push(cap(36, 392, '教学 stipulation：每实例缓存只驻留一个前缀（容量受限口径）；保留策略 stipulated「留多数派」（非严格 LRU —— 严格 LRU 留最近使用者，', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 408, 'Q 会短暂驻留并可被后续 Q 命中，h=0.8 依赖此 stipulation）；真实 KV 预算 60 GiB 可驻留上百份 384 MiB 前缀', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 426, 'load gate 教学简化：真实 gate 按实例作用不分前缀（llm-d TTFT load gate 超限破该实例全部粘性亲和）；此处为保 Q 命中可判定只封顶 P', { size: 9 }));
  body.push(cap(36, 444, '网关配置旋钮：prefixMinMatchLength（默认 0 禁用，按 128 字符 chunk 量子化）· kv_aware_threshold 2000 · llm-d TTFT load gate', { size: 9 }));

  return scene(720, 460, body, { label: '命中率负载权衡命题 1：热实例利用率 ρ_hot 等于 f 乘 λ 除 μ_inst 对 f 线性，临界热份额 f 星等于 ρ_gate 乘 μ_inst 除 λ 等于 0.7 乘 10 除 40 得 0.175；章脊 f 等于 0.8 大于 0.175 得 ρ_hot 3.2 大于等于 1 排队不稳定纯亲和必然过载；三策略稳态 round-robin h0.8 ρmax0.5 八份 3GiB，纯亲和 h1.0 ρmax3.2 两份 768MiB，gated 亲和 h1.0 ρmax0.8 八份 spill 78.1% 去重归零；保留策略 stipulated 留多数派非严格 LRU，h0.8 依赖此 stipulation' }).svg();
}

/* ============================================================
 * 6.2 §4（afterHeading）— Session affinity KV 复用：10.2×（签名）
 * ============================================================ */
function sessionAffinity() {
  const UID = 'c6g';
  const body = [];

  body.push(cap(36, 24, 'Session affinity KV 复用账（命题 2）：8 轮会话 sticky 2048 vs 均匀 20864 token —— 10.2× prefill 差', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '第 k 轮历史 H_k = (k−1)·Δ_hist（Δ=m+a=768）· 均匀放置以概率 1−1/n_inst=0.875 重算', { size: 9 }));
  // 8 轮历史增长条（H_k ×0.018 px/token，base y160）
  for (let k = 1; k <= 8; k++) {
    const x = 60 + (k - 1) * 76;
    const h = Math.max(2, (k - 1) * 768 * 0.018);
    body.push(`<rect class="dia-bar dia-bar-warm" x="${x}" y="${(160 - h).toFixed(1)}" width="56" height="${h.toFixed(1)}" rx="3"/>`);
    body.push(cap(x + 28, 174, `k=${k}`, { mono: true, size: 7, anchor: 'middle' }));
  }
  body.push(cap(60, 192, 'Σ H_k = 768×28 = 21504 token（等差级数 K(K−1)/2 = 28）', { mono: true, size: 8.5 }));

  body.push(cap(36, 210, 'P_sticky = K·m = 8×256 = 2048 token（每轮只 prefill 新消息，历史全命中）', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="36" y="222" width="57" height="16" rx="3"/>`);
  body.push(cap(101, 234, '2048', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 256, 'P_uniform = K·m + (1−1/n_inst)·Δ·K(K−1)/2 = 2048 + 0.875×21504 = 20864 token', { mono: true, size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="268" width="584" height="16" rx="3"/>`);
  body.push(cap(628, 280, '20864', { mono: true, size: 8.5 }));
  body.push(cap(36, 300, '10.2× · 折 prefill 时间（C_P=32983）：sticky 62.09 ms vs 均匀 632.56 ms，省 570.47 ms（每轮均值 7.76 vs 79.07 ms）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 324, '口径：理想线性不含排队与 decode；system prompt 512 全实例驻留（首轮后不重算）；回答 KV 由 decode 生成时已算，增量含 a', { size: 9 }));
  body.push(cap(36, 342, '第 8 轮 prompt = 512 + 7×768 + 256 = 6144 token · KV = 768 MiB ≤ 单卡 60 GiB 预算 —— 会话 KV 驻留可行', { size: 9 }));
  body.push(cap(36, 360, '边界：n_inst=1 两式相等（无路由自由度）；引擎驱逐/TTL 到期让 sticky 也 miss —— 亲和不是命中保证（同 6.1 §6 坑注）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 378, '多网关副本 sticky 状态必须共享（Redis 或一致性哈希）：各副本独立维护会话表 → 同会话下一轮被路由到不同实例，亲和失效', { size: 9 }));
  body.push(cap(36, 396, '实现：production-stack session · AIBrix session-affinity Redis-backed · llm-d session-affinity-scorer + previous_response_id', { size: 9 }));
  body.push(cap(36, 414, '会话亲和是 prefix 亲和的粗粒度特例（会话历史就是前缀），llm-d 同流水线不同 scorer 可叠加；Dynamo Global Router --router-policy affinity', { size: 9 }));

  return scene(720, 430, body, { label: 'Session affinity KV 复用账命题 2：K 等于 8 轮每轮新消息 m 等于 256 回答 a 等于 512 历史增量 Δ 等于 768，第 k 轮历史 H_k 等于 k 减 1 乘 768；理想 sticky 总 prefill 等于 K 乘 m 等于 2048 token，均匀放置期望等于 2048 加 0.875 乘 21504 等于 20864 token，10.2 倍差，折 prefill 时间 sticky 62.09 毫秒对均匀 632.56 毫秒省 570.47；差对 K 二次增长对 n_inst 单调增，n_inst 等于 1 差为零；多网关副本 sticky 状态须共享 Redis' }).svg();
}

/* ============================================================
 * 6.2 §7（afterHeading）— PD 路由 decode-first 两阶段决策（签名）
 * ============================================================ */
function pdTwoStage() {
  const UID = 'c6h';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'PD 路由 = decode-first 两阶段决策：选 D → decider 判命中 → 大 uncached suffix 才选 P —— 决策数 ×2', { size: 12, color: 'var(--ink-soft)' }));

  const s0 = node({ id: 's0', x: 36, y: 48, w: 280, h: 44, role: 'data', title: '请求 → EPP disagg-profile-handler', sub: '单 InferencePool + llm-d.ai/role 标签', titleSize: 10, subSize: 7.5 });
  const s1 = node({ id: 's1', x: 36, y: 112, w: 280, h: 44, role: 'proj', title: '(1) decode-profile：选 D', sub: 'KV-aware + load', titleSize: 10.5, subSize: 8 });
  const s2 = node({ id: 's2', x: 36, y: 176, w: 280, h: 48, role: 'attn', title: '(2) decider：D 上命中够大？', sub: '是否值得 disagg（conditional-disagg）', titleSize: 10.5, subSize: 8 });
  const s3 = node({ id: 's3', x: 36, y: 248, w: 280, h: 44, role: 'op', title: '(3) prefill-profile：选 P', sub: '否：大 uncached suffix', titleSize: 10.5, subSize: 8 });
  const s4 = node({ id: 's4', x: 36, y: 312, w: 280, h: 44, role: 'norm', title: '返回 P+D', sub: 'decode sidecar 读 x-llm-d-prefiller-host-port', titleSize: 10.5, subSize: 7.5 });
  nodes.push(s0, s1, s2, s3, s4); body.push(s0.svg, s1.svg, s2.svg, s3.svg, s4.svg);
  [[s0, s1, 0], [s1, s2, 0.3], [s2, s3, 0.6], [s3, s4, 0.9]].forEach(([a, b, d], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 0.9, delay: d, uid: UID, eid: `v${i}` }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });
  const donly = node({ id: 'donly', x: 400, y: 176, w: 280, h: 48, role: 'norm', title: '只发 D（省一跳 prefill + KV 传输）', sub: 'cache-hot decode worker 绕过 prefill（8.4 例外式）', titleSize: 9.5, subSize: 7 });
  nodes.push(donly); body.push(donly.svg);
  body.push(edge(s2, donly, { nodes, portFrom: s2.right, pulse: true, dur: 1.0, delay: 0.5, uid: UID, eid: 'yes' }));
  body.push(arrowHead(donly.left[0], donly.left[1], 1, 0));
  body.push(cap(330, 196, '是 → 只发 D', { size: 8.5, color: 'var(--seal-deep)' }));

  const P = node({ id: 'P', x: 400, y: 280, w: 130, h: 52, role: 'attn', title: 'P（prefill）', sub: '算 KV', titleSize: 10.5, subSize: 8 });
  const D = node({ id: 'D', x: 560, y: 280, w: 120, h: 52, role: 'norm', title: 'D（decode）', sub: '生成 → 流式回客户端', titleSize: 10.5, subSize: 7 });
  nodes.push(P, D); body.push(P.svg, D.svg);
  body.push(edge(P, D, { nodes, pulse: true, strong: true, dur: 0.8, delay: 1.2, uid: UID, eid: 'nixl' }));
  body.push(arrowHead(D.left[0], D.left[1], 1, 0));
  body.push(cap(545, 296, 'NIXL', { mono: true, size: 7, anchor: 'middle' }));
  body.push(cap(400, 352, 'KV 数据面不经网关（NIXL 直传）；网关只走控制面，带宽不随 KV 体积增长', { size: 8.5 }));
  body.push(cap(400, 368, 'role 过滤硬约束：Filter 阶段剔除角色不符候选，P 请求不落 decode-only', { size: 8.5 }));

  body.push(cap(36, 392, '引擎时序两路线：vLLM nixlv2 两阶段（prefill 带 kv_transfer_params + max_tokens=1 抑制输出，取 transfer params 注入 decode）', { size: 9.5 }));
  body.push(cap(36, 410, 'SGLang 并发（bootstrap_host/port/room 注入两请求，prefill 异步 decode 同步立即发）；prefill server error fallback decoder-only', { size: 9.5 }));
  body.push(cap(36, 428, 'production-stack disaggregated_prefill / _orchestrated + model-labels；AIBrix pd + standard overflow + bucketing', { size: 9.5 }));
  body.push(cap(36, 446, 'EPP 延迟预算按两阶段计（6.1 t_epp 口径 ×2，机制推断非实测）；部署形态四套 CRD 归 5.3，本章只讲路由视角', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 462, body, { label: 'PD 路由 decode-first 两阶段决策：请求到 EPP disagg-profile-handler，先跑 decode-profile 选 D，decider 判 D 上命中是否够大，是则只发 D 省一跳 prefill 加 KV 传输即 conditional-disagg，否有大 uncached suffix 则跑 prefill-profile 选 P 返回 P 加 D；decode pod routing sidecar 读 x-llm-d-prefiller-host-port 撮合，P 算 KV 经 NIXL 直传到 D，KV 数据面不经网关；role 过滤是硬约束，决策数乘 2' }).svg();
}

/* ============================================================
 * 6.3 §2（afterHeading）— token bucket 突发/速率账（签名）
 * ============================================================ */
function tokenBucket() {
  const UID = 'c6i';
  const body = [];

  body.push(cap(36, 24, 'token bucket：r 管长期速率，b 管突发容忍 —— 计量单位须与后端资源消耗单位（token）对齐', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 220, h: 160, label: 'token bucket' }));
  body.push(`<rect x="70" y="90" width="120" height="90" rx="8" fill="none" stroke="rgb(24 27 32 / 0.4)" stroke-width="1.4"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="70" y="120" width="120" height="60" rx="4" opacity="0.5"/>`);
  body.push(`<path class="dia-edge" d="M130 66 V90"/>`);
  body.push(arrowHead(130, 90, 0, 1));
  body.push(pathPulse('M130 66 V90', { dur: 1.2, delay: 0 }));
  body.push(cap(140, 72, '补充 r=10⁵ token/s', { size: 8 }));
  body.push(cap(196, 96, 'b=2×10⁵', { mono: true, size: 8 }));
  body.push(cap(196, 150, '桶位 β', { size: 8 }));
  body.push(`<path class="dia-edge" d="M190 160 H240"/>`);
  body.push(arrowHead(240, 160, 1, 0));
  body.push(cap(200, 176, '请求耗 k', { size: 8 }));
  body.push(cap(52, 196, '准入 iff β ≥ k（单租户 FCFS，否则等待/429）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(280, 56, '命题 1（突发上界）：A(τ) ≤ b + r·τ', { mono: true, size: 9.5 }));
  body.push(cap(280, 74, 'τ=1 s → 3×10⁵ token · τ=10 s → 1.2×10⁶', { mono: true, size: 8.5 }));
  body.push(cap(280, 90, 'τ→∞ 平均速率 → r；突发容忍窗 τ_burst = b/r = 2 s', { size: 8.5 }));
  body.push(cap(280, 106, 'b 买的是「以满速率多跑 2 秒」的权利', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(280, 130, '命题 2（桶容量下界）：b ≥ k_max 硬约束', { size: 9, weight: '650' }));
  body.push(cap(280, 146, 'b < k_max → 成本 k_max 请求永不准入（持续 429）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(280, 162, 'Envoy 逐字「costs more than max_tokens remains rejected」', { size: 7.5 }));
  body.push(cap(280, 178, 'b=0 拒每个请求；空桶等待 w=(k−β)/r，agent k=18432', { size: 8.5 }));
  body.push(cap(280, 194, '→ 18432/10⁵ = 0.184 s（大请求等待 ∝ token 成本）', { mono: true, size: 8.5 }));

  body.push(zone({ x: 36, y: 224, w: 316, h: 104, label: 'local rate limit（进程内桶）' }));
  body.push(cap(52, 258, 'max_tokens(b) / tokens_per_fill / fill_interval(→r)', { size: 8 }));
  body.push(cap(52, 274, '无令牌 429 + x-envoy-ratelimited · Retry-After ≥1 s', { size: 8 }));
  body.push(cap(52, 290, '多副本陷阱：N 副本各持一桶 → 聚合 N× 配置值', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 306, 'local_cluster_rate_limit 按副本缩放每请求成本拉回', { size: 8 }));
  body.push(zone({ x: 368, y: 224, w: 316, h: 104, label: 'global rate limit（RLS gRPC）' }));
  body.push(cap(384, 258, 'descriptor（tenant_id/model_name）查计数 · over limit 429', { size: 8 }));
  body.push(cap(384, 274, '计数集中（AIBrix Redis 共享 counter）跨副本一致', { size: 8 }));
  body.push(cap(384, 290, '代价：每请求一次 RLS 往返 · failure_mode_deny 定故障行为', { size: 8 }));
  body.push(cap(384, 306, '漏桶对照：输出整形恒定 r，压到达方差（§3 Kingman 红利）', { size: 8 }));

  body.push(cap(36, 348, '按 LLM token 计费：通用桶默认每请求 1 令牌（request-based）；须把每请求成本设成该请求 token 数', { size: 9.5 }));
  body.push(cap(36, 366, 'Agent Router（原 Envoy AI Gateway，2026-09-10 入 AAIF 更名；CRD/API group/CLI 不改名）usage-based rate limiting：', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 384, '走 Envoy Gateway Global Rate Limit API，从响应 input/output/total token 取用量 —— token 响应完成后计费（输出数须待生成结束）', { size: 9.5 }));
  body.push(cap(36, 402, '超限 429；KServe 0.21 docs 仍称「Envoy AI Gateway」（prose 滞后）；教学桶参数语义沿 Envoy local rate limit', { size: 9.5 }));
  body.push(cap(36, 420, '100 req/s 限流保护不了后端：100 chatbot=12.8 万 token/s vs 100 agent=184 万 token/s（14.4×）—— GPU 算力与 KV 带宽按 token 消耗', { size: 9.5 }));

  return scene(720, 436, body, { label: 'token bucket 按 token 限流：容量 b 等于 2 乘 10 的 5 次方补充速率 r 等于 10 的 5 次方 token 每秒，准入当且仅当桶位 β 大于等于请求成本 k；命题 1 突发上界 A τ 小于等于 b 加 r τ，突发容忍窗 b 除 r 等于 2 秒；命题 2 桶容量下界 b 大于等于 k_max 否则大请求永不准入，空桶等待 w 等于 k 减 β 除 r，agent k 等于 18432 等 0.184 秒；local 进程内桶多副本 N 倍陷阱对 global RLS gRPC Redis 共享 counter；Agent Router 原 Envoy AI Gateway 更名 usage-based token 响应完成后计费' }).svg();
}

/* ============================================================
 * 6.3 §3（afterHeading）— 两级排队：限流准入 → 引擎排队（签名）
 * ============================================================ */
function twoLevelQueue() {
  const UID = 'c6j';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '两级排队：限流准入 → 引擎排队 —— 延迟只是从引擎队列搬到限流队列，持续过载必须拒绝而非排队', { size: 12, color: 'var(--ink-soft)' }));

  const q0 = node({ id: 'q0', x: 36, y: 48, w: 240, h: 44, role: 'data', title: '请求到达（token 成本 k · 速率 d）', sub: '租户 B：r_B=368640 token/s · b_B=368640', titleSize: 9.5, subSize: 7 });
  const q1 = node({ id: 'q1', x: 36, y: 112, w: 240, h: 52, role: 'attn', title: '限流准入 token bucket', sub: 'β≥k? 准入 : 等待/429 · w=(k−β)/r（式 2）', titleSize: 10.5, subSize: 7.5 });
  const q2 = node({ id: 'q2', x: 36, y: 196, w: 240, h: 52, role: 'proj', title: '引擎排队 W_q（recap 1.3 式 9）', sub: 'ρ=λ_adm/μ · 极点 1/(1−ρ) · 正常 ρ≈0.702', titleSize: 10, subSize: 7.5 });
  const q3 = node({ id: 'q3', x: 36, y: 280, w: 240, h: 44, role: 'norm', title: 'GPU 服务（1/μ ≈ 0.028 s）', sub: 'W_q≈0.066 s · W_soj≈0.094 s 自洽', titleSize: 10, subSize: 7.5 });
  nodes.push(q0, q1, q2, q3); body.push(q0.svg, q1.svg, q2.svg, q3.svg);
  [[q0, q1, 0], [q1, q2, 0.4], [q2, q3, 0.8]].forEach(([a, b, d], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.0, delay: d, uid: UID, eid: `q${i}` }));
    body.push(arrowHead(b.top[0], b.top[1], 0, 1));
  });
  const rej = node({ id: 'rej', x: 340, y: 112, w: 180, h: 52, role: 'attn', title: '拒绝（429 + Retry-After）', sub: 'η_rej = 1 − r/d（式 4）· d=2r → 50%', titleSize: 9.5, subSize: 7.5 });
  nodes.push(rej); body.push(rej.svg);
  body.push(edge(q1, rej, { nodes, portFrom: q1.right, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'rej' }));
  body.push(arrowHead(rej.left[0], rej.left[1], 1, 0));
  body.push(cap(340, 184, '持续过载 d>r：排队无稳态（命题 3）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(340, 200, 'B(t)=(d−r)t 线性涨 · 队首等待 B/r→∞', { size: 8.5 }));
  body.push(cap(340, 216, '过载 10 s → 积压 3.6864×10⁶ token', { mono: true, size: 8 }));
  body.push(cap(340, 232, '排空须 B/r_B = 10 s（且过载不停继续涨）', { size: 8 }));

  body.push(zone({ x: 340, y: 260, w: 344, h: 130, label: '三态各管一段' }));
  body.push(cap(356, 294, '① d ≤ r：透明无感（全准入）', { size: 8.5 }));
  body.push(cap(356, 312, '② 突发 ≤ b：桶吸收零 SLO 损失', { size: 8.5 }));
  body.push(cap(356, 328, 'B 突发 2× 持续 1 s：超额 368640 恰 = b_B', { mono: true, size: 8 }));
  body.push(cap(356, 344, '满桶吸收全部突发，零拒绝零等待，1 s 回填', { size: 8 }));
  body.push(cap(356, 362, '③ 持续过载：必须拒绝（调大 b 救不了，命题 3 与 b 无关）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(356, 378, 'b = r×τ_burst 买「τ_burst 秒 2× 突发不伤 SLO」', { size: 8 }));

  body.push(cap(36, 410, '准入整形：λ_adm = min(λ, r/E[k])，把 ρ 压在 attainment 上界 0.722 下（recap 9.1）', { size: 9.5 }));
  body.push(cap(36, 428, 'r_cap = 0.722×35.6×4710.4 ≈ 1.21×10⁵ token/s/GPU · 4 GPU 合计 4.84×10⁵ ≥ 总需求 4.71×10⁵ —— 配额设在上限内不撞延迟极点', { size: 9.5 }));
  body.push(cap(36, 446, '漏桶整形方差红利：c_a² 1→0，Kingman 因子 (1+0.748)/2=0.874 → (0+0.748)/2=0.374，同 ρ 等待 ×0.428（代价漏桶队列等待+队满拒）', { size: 9.5 }));
  body.push(cap(36, 464, '限流两重 SLO 价值：① 压 ρ 在 attainment 上界下 ② 把引擎尾延迟爆炸转换成边缘显式拒绝（拒绝率成独立可用性 SLO）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 480, body, { label: '两级排队限流准入到引擎排队：请求到达 token 成本 k 速率 d，限流准入 token bucket β 大于等于 k 准入否则等待或 429，准入后引擎排队 W_q 利用率 ρ 等于 λ_adm 除 μ 极点 1 除 1 减 ρ 正常 ρ 约 0.702 W_q 约 0.066 秒，GPU 服务 1 除 μ 约 0.028 秒；持续过载 d 大于 r 排队无稳态命题 3 积压 B t 等于 d 减 r 乘 t 线性涨必须拒绝 η_rej 等于 1 减 r 除 d，d 等于 2r 拒 50%；三态 d 小于等于 r 透明、突发小于等于 b 桶吸收零损失、持续过载必须拒绝；准入整形把 ρ 压在 attainment 上界 0.722 下' }).svg();
}

/* ============================================================
 * 6.3 §4（afterHeading）— 多模型 DRF 主导份额（签名）
 * ============================================================ */
function drfMultiModel() {
  const UID = 'c6k';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '多模型 DRF：资源 = 每模型 token 速率容量 —— 平分主导份额 s_i = max_j a_ij/c_j（recap 2.4 不重证）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '两模型容量 c_1 = c_2 = 10×10⁴ token/s · A 单位需求 ⟨2,1⟩ · B ⟨1,2⟩（×10⁴）', { size: 9 }));
  body.push(cap(120, 83, '模型 1', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="130" y="72" width="187" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="320" y="72" width="93" height="18" rx="3"/>`);
  body.push(cap(421, 84, '10/10 饱和', { mono: true, size: 8 }));
  body.push(cap(120, 113, '模型 2', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="130" y="102" width="93" height="18" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="226" y="102" width="187" height="18" rx="3"/>`);
  body.push(cap(421, 114, '10/10 饱和', { mono: true, size: 8 }));
  body.push(cap(130, 136, 'seal=租户 A（chatbot）· soft=租户 B（agent）', { size: 8 }));
  body.push(cap(130, 152, 'progressive filling 同速率填充：3x ≤ 10 → x = 10/3 ≈ 3.33 单位', { size: 8.5 }));

  const s1 = node({ id: 's1', x: 36, y: 170, w: 316, h: 52, role: 'attn', title: 's_A = s_B = 2/3（主导份额拉平）', sub: 'A 看模型 1（6.67/10）· B 看模型 2（6.67/10）', mono: true, titleSize: 10.5, subSize: 8 });
  const s2 = node({ id: 's2', x: 368, y: 170, w: 316, h: 52, role: 'norm', title: '与 2.4 的 9 CPU/18 GB 例同构', sub: '各 2/3 —— 资源换成模型容量向量', titleSize: 10.5, subSize: 8 });
  nodes.push(s1, s2); body.push(s1.svg, s2.svg);
  body.push(edge(s1, s2, { nodes, pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 's' }));
  body.push(arrowHead(s2.left[0], s2.left[1], 1, 0));
  body.push(cap(36, 242, '终态 A ⟨6.67, 3.33⟩ · B ⟨3.33, 6.67⟩（×10⁴ token/s）；两模型容量同时饱和 —— DRF 对主导份额做 max-min', { size: 9 }));

  body.push(cap(36, 266, '加权 DRF = 付费分层：均衡 s_i/w_i，s_i/s_j = w_i/w_j；w_A=1 w_B=2 → B 主导份额是 A 的 2 倍', { size: 9.5 }));
  body.push(cap(36, 284, '平台旋钮：Kueue fairSharing.weight / Volcano queue weight（2.4 §6）；网关侧对应租户配额权重', { size: 9.5 }));
  body.push(cap(36, 302, 'AIBrix fairness vtc-basic + Redis 共享 counter；llm-d flowControl priority band + fairness + probabilistic admitter', { size: 9.5 }));
  body.push(cap(36, 320, '过载按概率丢弃而非全拒 —— 把拒绝分数式 (4) 平滑成概率准入；DRF 管「容量怎么分」，flowControl/vtc 管「准入怎么排」', { size: 9.5 }));
  body.push(cap(36, 338, '两层配额正交：批侧 ResourceQuota→ClusterQueue→Cohort 决定模型实例拿几张卡；网关侧 token 速率配额 q_quota+桶 b 管请求准入', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 356, '批侧配额充足（卡够）网关侧仍可能 token 配额耗尽被 429 —— 两道墙各管各的；守恒 Σa_i ≤ Σq_quota,i（2.2 式 2）', { size: 9.5 }));
  body.push(cap(36, 374, '主导份额定义翻译：2.4 资源下标 r → 本章模型下标 j（区别于限流补充速率 r）；五性质已在 2.4 命题 1-5 证明，本章只代入', { size: 9 }));

  return scene(720, 390, body, { label: '多模型 DRF 主导份额：资源是每模型 token 速率容量，s_i 等于 max_j a_ij 除 c_j；两模型容量各 10 乘 10 的 4 次方，租户 A 单位需求 2 1 B 1 2，progressive filling 同速率填充 3x 小于等于 10 得 x 等于 10 除 3，终态 A 6.67 3.33 B 3.33 6.67，s_A 等于 s_B 等于 2 3 两模型同时饱和，与 2.4 的 9 CPU 18 GB 例同构；加权 DRF 付费分层均衡 s_i 除 w_i；批侧配额与网关侧 token 配额两层正交' }).svg();
}

/* ============================================================
 * 6.3 §6（afterHeading）— 成本按资源归属：交叉补贴（签名）
 * ============================================================ */
function costAttribution() {
  const UID = 'c6l';
  const body = [];

  body.push(cap(36, 24, '成本按资源归属（式 6）：cost_i = u_P·n_P·φ_P,i + u_D·n_D·φ_D,i —— 平摊让轻负载补贴重负载', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '章脊 u_P=u_D=2 USD/GPU-h（教学）· n_P=4 · n_D=45 → prefill 池 8 USD/h · decode 池 90 USD/h · 合计 98', { size: 9 }));
  body.push(cap(120, 83, 'chatbot', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="130" y="72" width="11" height="18" rx="2"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="144" y="72" width="9" height="18" rx="2"/>`);
  body.push(cap(160, 84, '6.512 USD/h（8×0.454 + 90×0.032）', { mono: true, size: 8 }));
  body.push(cap(120, 113, 'agent', { size: 8.5, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="130" y="102" width="13" height="18" rx="2"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="146" y="102" width="261" height="18" rx="3"/>`);
  body.push(cap(415, 114, '91.488 USD/h（8×0.546 + 90×0.968）', { mono: true, size: 8 }));
  body.push(cap(130, 136, 'warm=prefill 按 FLOPs 份额（45.4%/54.6%）· ink=decode 按 KV 份额（3.2%/96.8%）· 合计 98 USD/h 守恒', { size: 8 }));

  body.push(cap(36, 160, '折单位成本（USD/M tokens）：chatbot 368.64 M/h · agent 1327.1 M/h', { size: 9 }));
  body.push(cap(150, 189, 'chatbot 归属', { size: 8, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="160" y="178" width="53" height="16" rx="3"/>`);
  body.push(cap(221, 190, '0.0177', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 219, '平摊', { size: 8, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="160" y="208" width="173" height="16" rx="3"/>`);
  body.push(cap(341, 220, '0.0578', { mono: true, size: 8.5 }));
  body.push(cap(150, 249, 'agent 归属', { size: 8, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="160" y="238" width="207" height="16" rx="3"/>`);
  body.push(cap(375, 250, '0.0689', { mono: true, size: 8.5 }));
  body.push(cap(420, 190, 'agent 每 token 成本', { size: 8.5 }));
  body.push(cap(420, 204, '= chatbot 的 3.9 倍', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(420, 232, 'chatbot 平摊/归属 = 3.3×', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(420, 246, 'agent 平摊/归属 = 0.84×', { size: 8.5 }));
  body.push(cap(420, 260, '→ chatbot 补贴 agent', { size: 8.5, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 288, '交叉补贴账：平摊 0.0578 对两段不公平 —— agent 贡献 54.6% prefill FLOPs、96.8% decode KV（重负载），chatbot 轻负载', { size: 9.5 }));
  body.push(cap(36, 306, '按资源归属计费才把成本压到真实消耗上；与 DRF 同源：按主导资源份额分容量/分成本，而非按单一标量（token 数）平摊', { size: 9.5 }));
  body.push(cap(36, 324, '口径注：归属规则非唯一（教学规则 prefill 按 FLOPs、decode 按 KV；也可按 GPU·时间或段独立 sizing）—— 关键在按资源消耗结构归属', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 342, '任何抹掉结构的平摊都产生交叉补贴（9.1 已证两段主导不同账）；真实 TCO 还须加存储/网络/运维（本章只计 GPU 租金）', { size: 9.5 }));
  body.push(cap(36, 360, '治理三件各管一段：配额（管多少，descriptor tenant×model 二维桶）· 计量（用多少）· 路由（去哪里，InferenceModelRewrite canary）', { size: 9.5 }));
  body.push(cap(36, 378, '成本通式 recap（9.1 式 12）：USD/M = (u_P·n_P + u_D·n_D)/(Ṫ/10⁶) = 98/1695.7 = 0.0578（全 token 口径 Ṫ=471040 token/s）', { size: 9 }));

  return scene(720, 394, body, { label: '成本按资源归属式 6：cost_i 等于 u_P n_P 乘 prefill FLOPs 份额加 u_D n_D 乘 decode KV 份额；章脊 prefill 池 8 USD 每小时 decode 池 90，chatbot 8 乘 0.454 加 90 乘 0.032 得 6.512，agent 8 乘 0.546 加 90 乘 0.968 得 91.488 合计 98 守恒；折单位成本 chatbot 0.0177 agent 0.0689 USD 每 M token agent 是 chatbot 3.9 倍；平摊 0.0578 chatbot 平摊为归属 3.3 倍 agent 0.84 倍即 chatbot 补贴 agent；归属规则非唯一关键按资源消耗结构归属与 DRF 同源' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 3\. /,
    title: 'EPP ext_proc 外挂决策：lwepp 仅 round-robin 参考，生产 scoring 在 llm-d-router',
    svg: eppExtProc,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 4\. /,
    title: 'Filter→Score→Pick：亲和是软偏好（0.505/0.410 → 负载升 0.390 反转 B 胜）',
    svg: filterScorePick,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 5\. /,
    title: '决策延迟账：T_be=t_epp·C_P≈66 token（2 ms 回本）· 队列避免 248 ms=124×',
    svg: decisionLatency,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/01-gateway-api-inference-extension',
    afterHeading: /^## 6\. /,
    title: '网关级命中放大：(1−k/n_inst)·Δt_hit=85.87 ms（毛比 42.9× / 净比 41.9）',
    svg: hitAmplification,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 1\. /,
    title: '两层调度：网关选实例（每请求一次）/ 引擎选 iteration（continuous batching）',
    svg: twoLayerScheduling,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 3\. /,
    title: '临界热份额 f*=ρ_gate·μ_inst/λ=0.175：f=0.8 纯亲和 ρ_hot=3.2 必然过载',
    svg: criticalHotShare,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 4\. /,
    title: 'Session affinity 复用账：8 轮 sticky 2048 vs 均匀 20864 token（10.2×）',
    svg: sessionAffinity,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/02-routing-load-balancing',
    afterHeading: /^## 7\. /,
    title: 'PD 路由 decode-first 两阶段：decider conditional-disagg，KV 数据面不经网关',
    svg: pdTwoStage,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 2\. /,
    title: 'token bucket：A(τ)≤b+rτ · 空桶等待 k/r · b≥k_max（Agent Router 响应完成后计费）',
    svg: tokenBucket,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 3\. /,
    title: '两级排队：限流准入→引擎 W_q，持续过载必须拒绝 η_rej=1−r/d（d=2r 拒 50%）',
    svg: twoLevelQueue,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 4\. /,
    title: '多模型 DRF：资源=模型容量向量，s_A=s_B=2/3（两模型同时饱和）',
    svg: drfMultiModel,
  },
  {
    dim: 'cluster',
    slug: '06-ai-gateway/03-rate-limiting-quota-governance',
    afterHeading: /^## 6\. /,
    title: '成本按资源归属：agent 0.0689 vs chatbot 0.0177 USD/M（3.9×），平摊交叉补贴',
    svg: costAttribution,
  },
];