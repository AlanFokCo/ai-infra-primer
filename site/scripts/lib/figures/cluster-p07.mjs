// cluster P7（07-colocation）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p05.mjs（浅色纸面 + 朱砂印章红 #A83228）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。kit edge 显式 portFrom 避端口变异穿卡。
// 图晚于章 fix（W4 章 fix 闭环 S2 全 addressed 后产图）：caption 与章正文同步——
// reclaim 简化式 (1−u_CPU)·C_cap·s_safe ↔ 实现式 limit−reservation（量级一致口径不同，reservation 是预测量）/
// 7.2 hard-SLO（A_on≥0.99）TP ceiling 43.75（w_BE=7 非 4，full-grid 平台区 w_BE<7 被 7 支配）/
// CAT 12+4=16 守恒（CBM 0x0fff/0xf000）/ MBA 8×0.5×10=40 GB/s（每核节流非全局帽）/
// 7.3 ROI 边际口径 savings 18432 / 净 16124.8（384 专用训练卡，card-equiv fleet 4096→3712，非 fleet 平均除 19777.1）/
// tidal tick 20:00（昼 08-20 夜 20-08，释放 768 卡，推理 busy 守恒 1228.8）/ break-even 14.1 min /
// 利用率一手数字六组各自口径禁横比（整体利用率/平均利用率/可用 CPU 增量/GPU 分配率四个不同量）。
// census（无语言围栏 0 计）：7.1 block0 昼夜摆动曲线；7.2 block0 干扰五通道 / block1 CAT-MBA 耦合 / block2 检测-抑制闭环。
//   7.3 昼夜潮汐在 ```text 带语言围栏 → 管线逐字保留代码面板（非 census 块），矢量签名走 afterHeading 补全（沿 W3 先例）；
//   7.1/7.2 的 yaml/bash 教学配置带语言豁免。
// 签名插入：7.1 §3 QoS 五类 / §4 reclaim 流 / §5 Katalyst / §7 利用率口径；
//           7.2 §3 CAT way / §5 Pareto / §6 suppress+memQoS；7.3 §2 指标族+聚合 / §4 潮汐 / §5 break-even / §7 ROI / §8 headroom。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p05 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（L 形/回环/折线/曲线通道用 path 直写；渐变引用页面级固定 id）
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

// Catmull-Rom → 三次贝塞尔平滑曲线（折线点列 → 论文级光滑路径，供曲线图与 pathPulse 复用）
const smoothPath = (pts) => {
  if (pts.length < 2) return '';
  let d = `M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    const c1x = p1[0] + (p2[0] - p0[0]) / 6, c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6, c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  return d;
};

/* ============================================================
 * 7.1 §2（block 0）— 在线昼夜摆动 + 离线填谷（混部级差收益）
 * ============================================================ */
function diurnalFill() {
  const UID = 'c7a';
  const body = [];
  body.push(cap(36, 24, '在线昼夜摆动 + 离线填谷：混部收益来自级差 —— 离线吃在线的闲置，不是在线的份额', { size: 12, color: 'var(--ink-soft)' }));

  // 坐标：t 0..24 → x70..670（25 px/h）；u 0..1 → y252..62（190 px）
  const X = (t) => 70 + 25 * t, Y = (u) => 252 - 190 * u;
  const online = [[0, 0.18], [4, 0.15], [6, 0.2], [8, 0.5], [10, 0.85], [12, 0.95], [14, 1.0], [16, 0.9], [18, 0.6], [20, 0.25], [22, 0.18], [24, 0.18]].map(([t, u]) => [X(t), Y(u)]);
  const total = [[0, 0.6], [4, 0.6], [6, 0.6], [8, 0.75], [10, 0.95], [12, 1.0], [14, 1.0], [16, 0.95], [18, 0.8], [20, 0.6], [22, 0.6], [24, 0.6]].map(([t, u]) => [X(t), Y(u)]);
  // 网格 + 轴
  [[1.0, '1.0'], [0.6, '0.6'], [0.2, '0.2'], [0.0, '0.0']].forEach(([u, lab]) => {
    body.push(`<line class="dia-edge" x1="70" y1="${Y(u)}" x2="670" y2="${Y(u)}" stroke-dasharray="2 4"/>`);
    body.push(cap(64, Y(u) + 3, lab, { mono: true, size: 7.5, anchor: 'end' }));
  });
  body.push(`<line class="dia-edge strong" x1="70" y1="252" x2="670" y2="252"/>`);
  body.push(`<line class="dia-edge strong" x1="70" y1="252" x2="70" y2="62"/>`);
  [[0, '0h'], [6, '6h'], [12, '12h'], [18, '18h'], [24, '24h']].forEach(([t, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(t)}" y1="247" x2="${X(t)}" y2="257"/>`);
    body.push(cap(X(t), 268, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  // 离线填谷阴影（total 与 online 之间）
  const fillD = `M${total.map((p) => p.join(' ')).join(' L')} L${online.slice().reverse().map((p) => p.join(' ')).join(' L')} Z`;
  body.push(`<path d="${fillD}" fill="var(--seal-wash)" opacity="0.65"/>`);
  const dOn = smoothPath(online), dTot = smoothPath(total);
  body.push(`<path class="dia-edge strong" d="${dOn}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(`<path class="dia-edge strong" d="${dTot}" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(pathPulse(dOn, { dur: 2.6, delay: 0 }));
  body.push(pathPulse(dTot, { dur: 2.6, delay: 0.5 }));
  body.push(cap(420, 52, '在线高峰 ≈1.0（昼）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(150, 185, '离线填谷到 0.6+', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(600, 185, '离线填谷', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(110, 240, '在线低谷 <0.2（深夜）', { size: 8 }));

  body.push(cap(36, 296, '分池：在线池深夜 0.2 以下空转；混部：离线把谷填到 0.6 以上（教学示意，非实测曲线）', { size: 9.5 }));
  body.push(cap(36, 314, '混部 = LS/BE 同机分级：LS 吃 request 份额，BE 只吃 reclaim（§4）；两个在线服务共驻不叫混部（无级差，只有争用，干扰归 7.2）', { size: 9.5 }));
  body.push(cap(36, 332, '动机一手：ByteDance 23%→60% / Alibaba 10%→45%（企业披露，§7 口径锁定禁横比）；GPU 闲置更夸张（ASI 在线推理 SM 中位 6%）', { size: 9.5 }));
  body.push(`<line class="dia-edge strong" x1="36" y1="350" x2="56" y2="350" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(cap(62, 353, '在线 LS（昼夜摆动）', { size: 8 }));
  body.push(`<line class="dia-edge strong" x1="220" y1="350" x2="240" y2="350" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(cap(246, 353, '混部合计（离线 BE 填谷）', { size: 8 }));
  return scene(720, 368, body, { label: '在线推理负载昼夜摆动与离线训练填空：在线白天高峰接近 1 深夜低谷低于 0.2，混部后离线 BE 把谷填到 0.6 以上，阴影区为离线占用；混部收益来自级差，离线吃在线闲置不是在线份额，LS 吃 request 份额 BE 只吃 reclaim；分池在线池深夜空转，动机一手 ByteDance 23 到 60 Alibaba 10 到 45 企业披露禁横比' }).svg();
}

/* ============================================================
 * 7.1 §3（afterHeading）— Koordinator QoS 五类 + 扩展资源（签名）
 * ============================================================ */
function qosFiveClasses() {
  const UID = 'c7b';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'Koordinator QoS 五类 + 扩展资源：reclaim 记独立 batch/mid-cpu，不放大原生 allocatable', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 300, h: 252, label: 'QoS 五类（资源确定性 高→低）' }));
  const qos = [
    ['SYSTEM', 'op', '系统进程 · 延迟须保但限用量上限', 'K8S 映射：无'],
    ['LSE', 'proj', '独占预留 · 独立资源池（极少用）', 'Guaranteed · 中间件类'],
    ['LSR', 'proj', '预留绑核 · 求确定性', 'Guaranteed · 延迟极敏感在线'],
    ['LS', 'data', '共享弹性 · 抗突发', 'Guaranteed/Burstable · 在线推理'],
    ['BE', 'attn', '尽力而为 · 极端情况可被杀', 'BestEffort · 离线批处理/训练'],
  ];
  qos.forEach(([name, role, sem, map], i) => {
    const y = 74 + i * 38;
    body.push(`<g class="dia-node dia-node-${role}"><rect x="52" y="${y}" width="88" height="30" rx="6"/></g>`);
    body.push(cap(96, y + 19, name, { mono: true, size: 9, anchor: 'middle' }));
    body.push(cap(150, y + 13, sem, { size: 7.8 }));
    body.push(cap(150, y + 26, map, { size: 7.3 }));
  });
  body.push(cap(52, 282, 'LS 吃 request 份额，BE 只吃 reclaim（级差）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 352, y: 44, w: 332, h: 252, label: '扩展资源（kubernetes.io 前缀）' }));
  const batch = node({ id: 'batch', x: 368, y: 74, w: 144, h: 44, role: 'cache', title: 'batch-cpu/memory', sub: '短期 reclaim · 瞬时闲置', titleSize: 9.5, subSize: 7 });
  const mid = node({ id: 'mid', x: 524, y: 74, w: 144, h: 44, role: 'norm', title: 'mid-cpu/memory', sub: '长期 · N-sigma 预测', titleSize: 9.5, subSize: 7 });
  nodes.push(batch, mid); body.push(batch.svg, mid.svg);
  body.push(cap(368, 136, 'milli-core/bytes · 旧 koordinator.sh 前缀 deprecated', { size: 8 }));
  body.push(cap(368, 152, 'batch 随时可收回 → 短命 BE；mid 保守 → 较长命 mid', { size: 8 }));
  const be = node({ id: 'be', x: 368, y: 172, w: 120, h: 40, role: 'attn', title: 'BE Pod request', sub: 'cpu 1 core', titleSize: 9, subSize: 7 });
  const wh = node({ id: 'wh', x: 524, y: 172, w: 144, h: 40, role: 'proj', title: 'ColocationProfile', sub: 'webhook 转换', titleSize: 9, subSize: 7 });
  nodes.push(be, wh); body.push(be.svg, wh.svg);
  body.push(edge(be, wh, { nodes, portFrom: be.right, portTo: wh.left, pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 'w' }));
  body.push(arrowHead(wh.left[0], wh.left[1], 1, 0));
  body.push(cap(368, 232, '→ batch-cpu "1000" milli + 注入 qosClass/priorityClassName/schedulerName', { size: 7.8 }));
  body.push(cap(368, 250, 'ClusterColocationProfile CRD（config.koordinator.sh/v1alpha1）', { mono: true, size: 7.3 }));
  body.push(cap(368, 282, 'batch/mid 语义差 = 短期瞬时 vs 长期预测（§4.2）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 314, 'Priority 四档（调度排队位置，与 QoS 运行时隔离二维）：', { size: 9.5 }));
  [['koord-prod [9000,9999]', 36, 'proj'], ['koord-mid [7000,7999]', 198, 'data'], ['koord-batch [5000,5999]', 360, 'cache'], ['koord-free [3000,3999]', 522, 'op']].forEach(([t, x, role]) => {
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="324" width="150" height="28" rx="6"/></g>`);
    body.push(cap(x + 75, 342, t, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(36, 380, 'QoS 与 Priority 二维：priority 管调度排队位置，QoS 管运行时隔离待遇；不是所有组合合法（离线标 LSR 会挤占在线预留池）', { size: 9.5 }));
  body.push(cap(36, 398, '节点侧隔离（细节归 7.2）：Group Identity（LSR/LS=2、BE=−1）/ RDT resctrl（BE catRangeEndPercent 30）/ PSI·CPI 检测', { size: 9.5 }));
  body.push(cap(36, 416, '控制面三组件 Koord-Scheduler/Descheduler/Manager + Koordlet（DaemonSet）+ RuntimeProxy（拦截 CRI 设 cgroup）', { size: 9.5 }));
  body.push(cap(36, 434, '不替换 kube-scheduler：scheduler-framework 插件 + 节点侧 DaemonSet 隔离；CNCF Sandbox 项目（v1.8.0）', { size: 9.5 }));
  return scene(720, 452, body, { label: 'Koordinator QoS 五类 SYSTEM LSE LSR LS BE 按资源确定性分级，K8S 映射 LSE LSR Guaranteed LS Guaranteed Burstable BE BestEffort；扩展资源 kubernetes.io batch-cpu batch-memory 短期瞬时闲置 mid-cpu mid-memory 长期 N-sigma 预测，旧 koordinator.sh 前缀 deprecated；ColocationProfile webhook 把 BE Pod request 1 core 转 batch-cpu 1000 milli 并注入 qosClass priorityClassName schedulerName；Priority 四档 koord-prod mid batch free 与 QoS 二维' }).svg();
}

/* ============================================================
 * 7.1 §4（afterHeading）— reclaim 资源流 + 守恒命题 1（签名）
 * ============================================================ */
function reclaimFlow() {
  const UID = 'c7c';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'reclaim 资源流：在线 unused → 离线 —— 简化式 (1−u_CPU)·C_cap·s_safe vs 实现式 limit−reservation', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '脊节点 allocatable 96 核（教学）：在线 request 80 = usage 20 + 闲置 60', { size: 9.5 }));
  // 96 核条（unit 6.75 px/核）：usage 20 / 闲置 60 / 未分配 16
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="64" width="135" height="24" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="171" y="64" width="405" height="24" rx="3"/>`);
  body.push(`<rect class="dia-mx-off" x="576" y="64" width="108" height="24" rx="3"/>`);
  body.push(cap(103, 104, '在线 usage 20', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(373, 104, '闲置 60（reclaim 来源）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(630, 104, '未分配 16', { mono: true, size: 8, anchor: 'middle' }));

  const idle = node({ id: 'idle', x: 36, y: 120, w: 150, h: 48, role: 'data', title: '闲置 60 核', sub: '(1−u_CPU)·C_cap = 0.75×80', titleSize: 10.5, subSize: 7.5 });
  const safe = node({ id: 'safe', x: 222, y: 120, w: 150, h: 48, role: 'op', title: '× s_safe 0.8', sub: '安全系数吸收抖动', titleSize: 10.5, subSize: 7.5 });
  const batch = node({ id: 'batch', x: 408, y: 120, w: 180, h: 48, role: 'attn', title: 'R_batch = 48 核', sub: 'batch-cpu: 48000 milli', titleSize: 10.5, subSize: 7.5 });
  const be = node({ id: 'be', x: 600, y: 124, w: 84, h: 40, role: 'cache', title: '离线 BE', sub: '可抢占/续跑', titleSize: 9, subSize: 6.8 });
  nodes.push(idle, safe, batch, be); body.push(idle.svg, safe.svg, batch.svg, be.svg);
  body.push(edge(idle, safe, { nodes, portFrom: idle.right, portTo: safe.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(safe.left[0], safe.left[1], 1, 0));
  body.push(edge(safe, batch, { nodes, portFrom: safe.right, portTo: batch.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(batch.left[0], batch.left[1], 1, 0));
  body.push(edge(batch, be, { nodes, portFrom: batch.right, portTo: be.left, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(be.left[0], be.left[1], 1, 0));

  body.push(cap(36, 190, '口径注（简化式↔实现式）：Koordinator 实现 = limit − reservation（limit = 高优 Pod request，reservation = 基于历史 usage 预测未来用量）；', { size: 9 }));
  body.push(cap(36, 206, '简化式以 request 代 limit、瞬时 usage 代预测 reservation、乘性 s_safe 代余量 —— 量级一致口径不同；实现另受阈值 60 截断', { size: 9 }));

  body.push(zone({ x: 36, y: 222, w: 316, h: 112, label: 'N-sigma mid-tier（长期预测，更保守）' }));
  body.push(cap(52, 254, 'Peak_v1 = mean + z·σ = 20 + 3×5 = 35 核', { mono: true, size: 8.5 }));
  body.push(cap(52, 272, 'Reclaimable[Mid] = 80 − 35 = 45 核', { mono: true, size: 8.5 }));
  body.push(cap(52, 290, 'Allocatable[Mid] = min(45, 57.6) = 45', { mono: true, size: 8.5 }));
  body.push(cap(52, 312, 'mid 45 < batch 48：命长须扛在线峰值回升', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 222, w: 316, h: 112, label: '阈值上限 + 命题 1 守恒' }));
  body.push(cap(384, 254, 'cpuReclaimThresholdPercent 60 → 96×0.6 = 57.6 ≥ 48 放行', { size: 8 }));
  body.push(cap(384, 272, '承诺 80+48 = 128 > 物理 96（超卖比 1.33）', { mono: true, size: 8.5 }));
  body.push(cap(384, 290, '物理用量 20+48 = 68 ≤ 96 ✓（离线只吃闲置折扣）', { mono: true, size: 8.5 }));
  body.push(cap(384, 312, 'u_CPU→1 闲置归零 → reclaim 须收回（§6 抢占）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 356, 'GPU 实例（式 5）：R_GPU = (1−u_GPU)·C_cap·s_safe = 0.94×100×0.8 = 75.2 GPU 闲置算力（u_GPU = ASI 在线推理 SM 中位 6%）', { size: 9.5 }));
  body.push(cap(36, 374, '兑现走共享策略（1.2：time-slicing/MIG/MPS，Σu_GPU,i ≤ 1 + 显存约束），非 batch-gpu —— GPU 扩展资源整数、requests=limits、不可超卖', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 398, 'reclaim 是条件超卖：条件是「在线持续低载」；超卖改变准入计数，不是物理供给（与 1.2 time-slicing advertise 策略层同构）', { size: 9.5 }));
  body.push(cap(36, 416, '坑：把 batch-cpu 48000 当多出 48 核物理算力 —— 在线回升时离线被抢占/驱逐反复重启；离线作业必须可抢占/可续跑（checkpoint 归 3.3）', { size: 9.5 }));
  body.push(cap(36, 434, 'memory 阈值 65 / policy usage（request 只回收未分配）；N-sigma v2 取节点级 v1 与逐 Pod 之和较大者（更保守）', { size: 9 }));
  return scene(720, 452, body, { label: 'reclaim 资源流在线 unused 到离线：脊节点 96 核在线 request 80 等于 usage 20 加闲置 60，闲置乘安全系数 0.8 得 R_batch 48 核即 batch-cpu 48000 milli 给离线 BE；简化式 1 减 u_CPU 乘 C_cap 乘 s_safe 与实现式 limit 减 reservation 量级一致口径不同，reservation 是预测量；N-sigma Peak 35 mid 45 小于 batch 48 更保守；阈值 96 乘 0.6 等于 57.6；命题 1 承诺 128 大于物理 96 但物理用量 68 小于等于 96 条件超卖；GPU R_GPU 75.2 兑现走共享策略非 batch-gpu' }).svg();
}

/* ============================================================
 * 7.1 §5（afterHeading）— Katalyst 动态超卖比 + 整机潮汐对照（签名）
 * ============================================================ */
function katalystContrast() {
  const UID = 'c7d';
  const body = [];
  body.push(cap(36, 24, 'Katalyst 对照：直接放大 node allocatable（动态超卖比）—— 与 Koordinator 记独立扩展资源差在「超卖记在哪」', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 150, label: '动态超卖比（NodeOvercommitConfig）' }));
  body.push(cap(52, 76, 'resourceOvercommitRatio 配置 2.5（上限）', { mono: true, size: 8.5 }));
  body.push(cap(52, 94, '实算 cpu 1.54 / memory 1.93（按负载下调）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 112, 'target load 0.6 · estimated cpuload 0.4 · sync 10s', { size: 8 }));
  body.push(cap(52, 130, '直接放大 allocatable（KCNR cpu_overcommit_ratio）', { size: 8.5 }));
  body.push(cap(52, 148, 'reclaimed = total − reserve（44k→42k→40k millicpu）', { size: 8 }));
  body.push(cap(52, 174, 'QRM hint provider 需 KubeWharf enhanced K8S', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 368, y: 44, w: 316, h: 150, label: 'QoS 四级（CPU 主导）+ 整机潮汐' }));
  body.push(cap(384, 76, 'dedicated_cores 独占绑核 / shared_cores 共享池', { size: 8.5 }));
  body.push(cap(384, 94, 'reclaimed_cores 超卖回收（可抑制/驱逐）', { size: 8.5 }));
  body.push(cap(384, 112, 'system_cores 系统预留', { size: 8.5 }));
  body.push(cap(384, 136, 'Tidal（≥v0.4.0）：TideNodePool 整机独占', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 154, 'HPA/CronHPA 夜间释放在线节点 → offline 池', { size: 8 }));
  body.push(cap(384, 174, 'reserve offline 25% / online 10%（切换不切满）', { size: 8 }));

  // allocatable 放大示意（unit 3 px/核）
  body.push(cap(36, 214, 'allocatable 放大示意（cpu 实算比例 1.54）：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="222" width="288" height="16" rx="3"/>`);
  body.push(cap(332, 234, '原生 96 核', { mono: true, size: 8 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="36" y="244" width="443" height="16" rx="3" opacity="0.55"/>`);
  body.push(cap(487, 256, '96×1.54 ≈ 148 核（准入计数，非物理供给）', { mono: true, size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 284, '关键差异：', { size: 9.5, weight: '650' }));
  body.push(cap(36, 302, '超卖资源：Koordinator 独立 batch/mid 扩展资源 vs Katalyst 放大 allocatable + reclaimed 扩展资源', { size: 9 }));
  body.push(cap(36, 320, 'kubelet：Koordinator 兼容原生 + RuntimeProxy/NRI vs Katalyst QRM 扩展（需换 enhanced K8S 发行版）', { size: 9 }));
  body.push(cap(36, 338, '混部粒度：Koordinator 单机混部 + 干扰检测抑制 vs Katalyst 单机混部 + 整机潮汐独占', { size: 9 }));
  body.push(cap(36, 356, '隔离：Group Identity/RDT/PSI/CPI vs cgroup/RDT/iocost/tc；调度：scheduler-framework 插件 vs scheduler v2', { size: 9 }));
  body.push(cap(36, 382, '整机潮汐 = 节点级独占（一节点同一时刻只跑 online 或 offline），非单机混部：免干扰、付迁移成本（7.3 §5）；低运维路线', { size: 9.5 }));
  body.push(cap(36, 400, '选型：已有原生 K8S + 细粒度单机混部 → Koordinator；可换发行版 + 低运维整机潮汐 → Katalyst（出身 Alibaba vs ByteDance）', { size: 9.5 }));
  body.push(cap(36, 418, '两者都把「在线 request 容量」（准入守恒 §4 命题 1）与「在线实际用量」（负载感知放置 + reclaim 计算）分开看', { size: 9.5 }));
  return scene(720, 436, body, { label: 'Katalyst 对照 Koordinator：Katalyst 动态超卖比 NodeOvercommitConfig 配置 2.5 实算 cpu 1.54 memory 1.93 直接放大 node allocatable，QRM 需 KubeWharf enhanced K8S；QoS 四级 dedicated shared reclaimed system_cores；整机潮汐 TideNodePool 整机独占 HPA CronHPA 夜间释放 reserve offline 25 online 10；Koordinator 记独立扩展资源兼容原生 kubelet 单机混部干扰隔离；选型已有原生 K8S 细粒度选 Koordinator 可换发行版低运维选 Katalyst' }).svg();
}

/* ============================================================
 * 7.1 §7（afterHeading）— 混部利用率账 + 一手口径禁横比（签名）
 * ============================================================ */
function utilizationCaliber() {
  const UID = 'c7e';
  const body = [];
  body.push(cap(36, 24, '混部利用率账：(在线 usage + 离线 usage) / 物理容量 —— 分母用物理容量非 request 之和；一手数字各带口径禁横比', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '脊节点代入（§4 账，unit 6.75 px/核）：', { size: 9.5 }));
  // 分池 20/96
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="64" width="135" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="171" y="64" width="513" height="20" rx="3"/>`);
  body.push(cap(36, 100, '分池：在线独占 20/96 ≈ 20.8%', { mono: true, size: 8.5 }));
  // 混部 68/96
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="110" width="135" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="171" y="110" width="324" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="495" y="110" width="189" height="20" rx="3"/>`);
  body.push(cap(36, 146, '混部：(20+48)/96 ≈ 70.8%（提升 3.4×，离线吃闲置 60 里的 48，未挤在线实占 20）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 164, '分母误用（request 之和 128）：68/128 ≈ 53.1% —— 人为压低；超卖承诺（128 核）不进分母', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 178, w: 648, h: 196, label: '集群级一手数字（口径各异，禁横比）' }));
  const rows = [
    ['ByteDance Katalyst 博客', '23%→60%', '核心集群整体利用率（K8S+Yarn 联合管控，企业披露 [C]）'],
    ['Alibaba Cluster Data', '10%→45%', '平均集群资源利用率（在离线混部，企业披露 [C]）'],
    ['Koordinator 1.0 博客', '混部 CPU >50%', '混部 CPU 利用率（非整体；2021 双11 超千万核省 >50% 成本 [C]）'],
    ['Google EuroSys\'21', '可用 CPU +10-16%', '峰值预测超卖可用 CPU 增量（非利用率绝对值 [B]）'],
    ['Borg EuroSys\'15', '~20% 负载 reclaimed', 'median cell 工作负载占比（分池需 +20-30% 机器 [B]）'],
    ['ASI OSDI\'26', 'GPU 分配率 68%→93%', '分配率 ≠ 有效利用率（SM 中位才 6%，155410 GPU [B]）'],
  ];
  rows.forEach(([src, num, cal], i) => {
    const y = 214 + i * 26;
    body.push(cap(52, y, src, { size: 8.3 }));
    body.push(cap(232, y, num, { mono: true, size: 8.3, color: 'var(--seal-deep)' }));
    body.push(cap(372, y, cal, { size: 7.6 }));
  });

  body.push(cap(36, 394, '坑：把「23→60 / 10→45 / +10-16% / 68→93」排成收益排行榜 —— 整体利用率 / 平均利用率 / 可用 CPU 增量 / GPU 分配率是四个不同的量', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 412, 'P90 ≠ 平均：MLaaS 8-GPU 机 P90 82%（少数满载实例拉高 P90，实例 SM 中位 0.042）；ACK demo 28%→86% 是演示口径，不作生产证据', { size: 9 }));
  body.push(cap(36, 430, '收益结构 = 在线闲置 × 离线可填比例 × 安全折扣（式 1 s_safe + §6 在线优先是旋钮；干扰隔离 7.2 决定旋钮能拧多大）', { size: 9.5 }));
  return scene(720, 448, body, { label: '混部利用率账分子在线 usage 加离线 usage 分母物理容量：脊节点分池 20 除 96 约 20.8% 混部 20 加 48 除 96 约 70.8% 提升 3.4 倍，分母误用 request 之和 128 压到 53.1%；集群级一手数字六组各带口径禁横比 ByteDance 23 到 60 核心集群整体 Alibaba 10 到 45 平均 Google 可用 CPU 加 10 到 16% 增量 Borg 约 20% 负载 reclaimed ASI GPU 分配率 68 到 93 非有效利用率；P90 非平均 MLaaS P90 82% 实例 SM 中位 0.042' }).svg();
}

/* ============================================================
 * 7.2 §2（block 0）— 混部干扰五通道 + 隔离原语（cgroup/RDT 互补）
 * ============================================================ */
function interferenceChannels() {
  const UID = 'c7f';
  const body = [];
  body.push(cap(36, 24, '混部干扰五通道 + 隔离原语：cgroup 限量（CPU 时间/内存字节/IO），RDT 限硬件 QoS（way/带宽）—— 互补正交', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 282, label: '脊节点 16 核（在线 8 + BE 8）/ 16 MiB LLC / 100 GB/s' }));
  body.push(cap(107, 78, '在线 LS（8 核）', { size: 9, anchor: 'middle' }));
  body.push(cap(257, 78, '离线 BE（8 核）', { size: 9, anchor: 'middle' }));
  body.push(cap(500, 78, '隔离原语 / 干扰通道', { size: 9, anchor: 'middle' }));
  const chans = [
    ['CPU 时间', 'cgroup cpu.max/weight + Group Identity', '通道1 CPU 调度延迟'],
    ['LLC 容量', 'RDT CAT（way 空间）', '通道2 LLC 容量驱逐'],
    ['内存带宽', 'RDT MBA（时间节流）', '通道3 内存带宽饱和'],
    ['网络/IO', 'cgroup io / tc', '通道4 网络带宽与包率'],
    ['GPU 共享', 'MIG/time-slicing（1.2）', '通道5 GPU SM 与显存带宽争用'],
  ];
  chans.forEach(([name, prim, desc], i) => {
    const y = 90 + i * 46;
    body.push(`<g class="dia-node dia-node-data"><rect x="52" y="${y}" width="110" height="34" rx="6"/></g>`);
    body.push(cap(107, y + 21, name, { size: 9, anchor: 'middle' }));
    body.push(`<g class="dia-node dia-node-attn"><rect x="202" y="${y}" width="110" height="34" rx="6"/></g>`);
    body.push(cap(257, y + 21, name, { size: 9, anchor: 'middle' }));
    // 双向争用箭头（静态，干扰非数据流）
    body.push(`<line class="dia-edge dash" x1="166" y1="${y + 17}" x2="198" y2="${y + 17}"/>`);
    body.push(arrowHead(198, y + 17, 1, 0));
    body.push(arrowHead(166, y + 17, -1, 0));
    body.push(cap(340, y + 14, prim, { size: 8.5 }));
    body.push(cap(340, y + 29, desc, { size: 7.8 }));
  });

  body.push(cap(36, 344, 'cgroup v2：cpu.max "$MAX $PERIOD" / cpu.weight / memory.min·low 保护 / memory.high 节流（不 OOM）/ io', { size: 9 }));
  body.push(cap(36, 362, 'cgroup 管不了 LLC 容量与内存带宽（cache way 与内存控制器不在 cgroup 计量对象）—— 通道 2/3 须靠 Intel RDT（§3-4）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 380, '一个 BE Pod 可同时被 cpu.max 限时间、CAT 限 way、MBA 限带宽 —— 三者正交；干扰 ≠ 容量不够（容量靠 reclaim 7.1，干扰靠隔离原语）', { size: 9.5 }));
  body.push(cap(36, 398, '边界反例：在线 request 80 只用 20 的「闲置」不是干扰，是 reclaim 来源；干扰是「你用了我也要用的物理通道」，不是「你预留了没用」', { size: 9.5 }));
  return scene(720, 416, body, { label: '混部干扰五通道与隔离原语：CPU 时间 cgroup cpu.max weight 加 Group Identity、LLC 容量 RDT CAT way 空间、内存带宽 RDT MBA 时间节流、网络 IO cgroup io tc、GPU 共享 MIG time-slicing；在线 LS 与离线 BE 经共享物理通道双向争用；cgroup 限量 CPU 时间内存字节 IO，RDT 限硬件 QoS way 带宽，互补正交，cgroup 管不了 LLC 与内存带宽须靠 RDT' }).svg();
}

/* ============================================================
 * 7.2 §3（afterHeading）— CAT 容量 way 守恒 + miss 账（签名）
 * ============================================================ */
function catWayConservation() {
  const UID = 'c7g';
  const body = [];
  body.push(cap(36, 24, 'CAT 切空间（容量 way）：exclusive 守恒 w_on + w_BE ≤ W_LLC（12+4=16）；少给 way ≠ 少给带宽', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 58, 'LLC 16 way × 1 MiB = 16 MiB（CBM 16 位掩码，每置位 bit 对应一个 way）', { mono: true, size: 9 }));
  // 16 way 格点：前 12 在线（ink），后 4 BE（hot 朱砂）
  for (let j = 0; j < 16; j++) {
    const cls = j >= 12 ? 'dia-mx-hot' : 'dia-mx-on';
    body.push(`<rect class="${cls}" x="${36 + j * 40}" y="70" width="36" height="36" rx="3"/>`);
  }
  body.push(cap(274, 124, 'K_on = w_on·ℓ_way = 12 MiB', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(594, 124, 'K_BE = 4 MiB', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 142, '在线 w_on=12（bit 0-11，CBM 0x0fff）', { size: 8.5 }));
  body.push(cap(400, 142, 'BE w_BE=4（bit 12-15，CBM 0xf000）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 166, '按位或 0x0fff | 0xf000 = 0xffff（= cbm_mask 100%）· 按位与 0x0fff & 0xf000 = 0（无重叠，exclusive）', { mono: true, size: 9 }));
  body.push(cap(36, 184, '命题 1：exclusive 模式 CBM 互不重叠 → 置位 bit 总数 ≤ 16；shareable（默认）允许重叠（重叠 way 共享填，容量和不守恒但物理 way 仍 16 个）', { size: 9 }));

  body.push(zone({ x: 36, y: 200, w: 316, h: 122, label: 'miss 率 m = max(0, 1 − K/ω)（空间→时间的桥）' }));
  body.push(cap(52, 232, 'BE：K=4, ω_BE=16 → m_BE = 1 − 4/16 = 0.75', { mono: true, size: 8.5 }));
  body.push(cap(52, 250, '在线：K=12, ω_on=12 → m_on = 0（恰好装下）', { mono: true, size: 8.5 }));
  body.push(cap(52, 274, 'BE 75% miss → 向内存带宽通道注入流量', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 292, '（CAT-MBA 耦合起点，§4）', { size: 8 }));
  body.push(zone({ x: 368, y: 200, w: 316, h: 122, label: 'Koordinator percent 接口' }));
  body.push(cap(384, 232, 'catRangeStart/EndPercent 按百分比映射 way', { size: 8.3 }));
  body.push(cap(384, 250, 'BE 默认 catRangeEndPercent 30（限约 30% way）', { size: 8.3 }));
  body.push(cap(384, 268, '16×0.30 = 4.8 way → 平台按整数 way 圆整', { size: 8.3 }));
  body.push(cap(384, 286, '教学取干净 4 way = 25%；min_cbm_bits / sparse_masks=0', { size: 8 }));
  body.push(cap(384, 302, '只支持连续 1 → way 分配是连续区间非任意散点', { size: 8 }));

  body.push(cap(36, 342, '坑：把 CAT 当带宽隔离 —— 给 BE 只分 4 way 不是把带宽限到 25%；miss 0.75 反而把大量流量灌进内存通道，带宽不降反升', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 360, 'CAT 限 cache 容量（空间）：少 way → miss 升 → 内存访问升 → 带宽需求升；带宽要靠 MBA 单独节（§4），两者方向相反', { size: 9.5 }));
  body.push(cap(36, 378, 'resctrl schemata（教学）：echo "L3:0=0fff" > p_on/schemata · echo "L3:0=f000" > p_be/schemata（exclusive 须先缩默认组避免重叠）', { mono: true, size: 8.5 }));
  return scene(720, 396, body, { label: 'CAT 切空间容量 way：LLC 16 way 每 way 1 MiB，exclusive 划分在线 12 way CBM 0x0fff BE 4 way 0xf000，12 加 4 等于 16 守恒，按位或 0xffff 按位与 0 无重叠；命题 1 exclusive CBM 互不重叠置位 bit 总数小于等于 16，shareable 允许重叠共享填；miss 率 m 等于 max 0 1 减 K 除 ω，BE 4 除 16 得 0.75 在线 12 除 12 得 0，BE 75% miss 向内存带宽通道注入流量是 CAT-MBA 耦合起点；Koordinator BE catRangeEndPercent 默认 30；坑 CAT 不是带宽隔离少 way 带宽需求反升' }).svg();
}

/* ============================================================
 * 7.2 §4（block 1）— CAT-MBA 经 miss 率耦合 + MBA 每核账
 * ============================================================ */
function catMbaCoupling() {
  const UID = 'c7h';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, 'CAT（空间）与 MBA（时间）经 miss 率耦合：CAT 定需求、MBA 定供给 —— 共同决定 BE stall 在哪一侧', { size: 12, color: 'var(--ink-soft)' }));

  const cat = node({ id: 'cat', x: 36, y: 52, w: 150, h: 46, role: 'proj', title: 'CAT 给 BE 少 way', sub: 'w_BE = 4', titleSize: 10, subSize: 7.5 });
  const miss = node({ id: 'miss', x: 222, y: 52, w: 150, h: 46, role: 'data', title: 'm_BE 升', sub: '1 − 4/16 = 0.75', titleSize: 10, subSize: 7.5 });
  const demand = node({ id: 'demand', x: 408, y: 52, w: 180, h: 46, role: 'attn', title: '带宽需求升', sub: '0.75×100 = 75 GB/s', titleSize: 10, subSize: 7.5 });
  const mba = node({ id: 'mba', x: 36, y: 128, w: 150, h: 46, role: 'op', title: 'MBA 给 BE 低 %', sub: 'f_MBA = 0.5', titleSize: 10, subSize: 7.5 });
  const bcap = node({ id: 'bcap', x: 222, y: 128, w: 150, h: 46, role: 'norm', title: '聚合帽 B_BE', sub: '8×0.5×10 = 40 GB/s', titleSize: 10, subSize: 7.5 });
  const stall = node({ id: 'stall', x: 408, y: 128, w: 180, h: 46, role: 'attn', title: 'BE 被节流 stall', sub: '需求 75 > 帽 40', titleSize: 10, subSize: 7.5 });
  nodes.push(cat, miss, demand, mba, bcap, stall);
  body.push(cat.svg, miss.svg, demand.svg, mba.svg, bcap.svg, stall.svg);
  body.push(edge(cat, miss, { nodes, portFrom: cat.right, portTo: miss.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(miss.left[0], miss.left[1], 1, 0));
  body.push(edge(miss, demand, { nodes, portFrom: miss.right, portTo: demand.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(demand.left[0], demand.left[1], 1, 0));
  body.push(edge(mba, bcap, { nodes, portFrom: mba.right, portTo: bcap.left, pulse: true, dur: 1.0, delay: 0.2, uid: UID, eid: 'c' }));
  body.push(arrowHead(bcap.left[0], bcap.left[1], 1, 0));
  body.push(edge(bcap, stall, { nodes, portFrom: bcap.right, portTo: stall.left, pulse: true, dur: 1.0, delay: 0.5, uid: UID, eid: 'd' }));
  body.push(arrowHead(stall.left[0], stall.left[1], 1, 0));
  // 耦合竖直边：需求 → stall 侧
  body.push(edge(demand, stall, { nodes, portFrom: demand.bottom, portTo: stall.top, pulse: true, dur: 0.9, delay: 0.8, uid: UID, eid: 'e' }));
  body.push(arrowHead(stall.top[0], stall.top[1], 0, 1));
  body.push(cap(508, 116, '耦合', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 112, 'CAT 链（空间→需求）', { size: 8 }));
  body.push(cap(36, 188, 'MBA 链（时间→供给）', { size: 8 }));

  body.push(zone({ x: 36, y: 200, w: 648, h: 92, label: '两配置对照（BE 饱和访问率折合 100 GB/s，教学）' }));
  body.push(cap(52, 240, '少 way + 高 MBA：w_BE=4 → m=0.75 → 需求 75 > 帽 40 → 带宽受限（stall 在内存）', { size: 8.5 }));
  body.push(cap(52, 260, '多 way + 低 MBA：w_BE=12 → m=0.25 → 需求 25 < 帽 40 → 容量宽松（stall 在 cache）', { size: 8.5 }));
  body.push(cap(52, 282, 'CAT 定 miss 率（带宽需求）、MBA 定 realized 带宽（供给）—— 须共配，不能只拧一个', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 306, w: 316, h: 112, label: 'MBA 每核语义（命题 2）' }));
  body.push(cap(52, 342, 'B_BE = n_BE·f_MBA·B_core = 8×0.5×10 = 40 ≤ 100', { mono: true, size: 7.8 }));
  body.push(cap(52, 360, '在线 8 核 100% → 80；帽和 120 > 100 峰值', { mono: true, size: 8 }));
  body.push(cap(52, 378, '同时饱和仍物理争用（帽是上限非保证）', { size: 8 }));
  body.push(cap(52, 400, '扩核 8→16：帽 80，守 40 须 f_MBA=0.25', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 306, w: 316, h: 112, label: '绝对带宽帽 + 在线保护' }));
  body.push(cap(384, 342, 'mba_MBps 软件控制器：MBM 读实际带宽', { size: 8 }));
  body.push(cap(384, 360, '反馈调百分比，actual < specified（绝对帽）', { size: 8 }));
  body.push(cap(384, 378, 'Koordinator mbaPercent 默认 100（只节 CAT）', { size: 8 }));
  body.push(cap(384, 400, '在线 w_on=12 → m_on=0 → 需求低 → 延迟稳', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 438, 'kernel SKL 示例：20 线程 50% 各 5 GB/s = 100 GB/s 打满 L3 external —— 百分比才 50% 却已无更多带宽（每核节流，非全局帽）', { size: 9 }));
  body.push(cap(36, 456, '坑：把 mbaPercent 50 当全局帽 50 GB/s —— 聚合随核数线性放大；扩核须同步下调百分比才能守住聚合帽', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 474, body, { label: 'CAT 空间与 MBA 时间经 miss 率耦合：CAT 给 BE 少 way w_BE 4 使 m_BE 0.75 带宽需求 75 GB/s，MBA 给 BE 低百分比 f 0.5 聚合帽 8 乘 0.5 乘 10 等于 40 GB/s，需求 75 大于帽 40 BE 被节流 stall 带宽受限；多 way w_BE 12 m 0.25 需求 25 小于帽 40 容量宽松；CAT 定需求 MBA 定供给须共配；命题 2 MBA 每核节流聚合随核数线性帽和 120 大于峰值 100 同时饱和争用，扩核守帽须降百分比，mba_MBps 软件控制器给绝对帽' }).svg();
}

/* ============================================================
 * 7.2 §5（afterHeading）— 干扰-利用率 Pareto + full-grid 43.75（签名）
 * ============================================================ */
function paretoTradeoff() {
  const UID = 'c7i';
  const body = [];
  body.push(cap(36, 24, '干扰-利用率单调权衡（命题 3）：A_on 对 w_BE 非增、TP_BE 非减 —— 硬 SLO（A_on≥0.99）w_BE≤7，TP 封顶 43.75', { size: 11, color: 'var(--ink-soft)' }));

  // 坐标：w_BE 0..16 → x80..640（35 px/way）；A_on 0..1 → y240..60；TP 0..100 → y240..60
  const X = (w) => 80 + 35 * w, YA = (a) => 240 - 180 * a, YT = (t) => 240 - 1.8 * t;
  body.push(`<line class="dia-edge strong" x1="80" y1="240" x2="640" y2="240"/>`);
  body.push(`<line class="dia-edge" x1="80" y1="240" x2="80" y2="60"/>`);
  body.push(`<line class="dia-edge" x1="640" y1="240" x2="640" y2="60"/>`);
  [[0, '0'], [4, '4'], [7, '7'], [8, '8'], [12, '12'], [16, '16']].forEach(([w, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(w)}" y1="235" x2="${X(w)}" y2="245"/>`);
    body.push(cap(X(w), 258, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(360, 272, 'w_BE（BE way 数，f_MBA=100%）', { size: 8, anchor: 'middle' }));
  [['1.0', 60], ['0.5', 150], ['0', 240]].forEach(([lab, y]) => body.push(cap(74, y + 3, lab, { mono: true, size: 7.5, anchor: 'end' })));
  body.push(cap(40, 52, 'A_on', { mono: true, size: 8 }));
  [['100', 60], ['50', 150], ['0', 240]].forEach(([lab, y]) => body.push(cap(646, y + 3, lab, { mono: true, size: 7.5 })));
  body.push(cap(646, 52, 'TP_BE', { mono: true, size: 8 }));
  // A_on 曲线（平台到 w7 后降）
  const aPts = [[0, 1], [4, 1], [7, 1], [8, 0.9], [12, 0.643], [16, 0.5]].map(([w, a]) => [X(w), YA(a)]);
  const tPts = [[0, 0], [4, 25], [7, 43.75], [8, 50], [12, 75], [16, 100]].map(([w, t]) => [X(w), YT(t)]);
  const dA = smoothPath(aPts), dT = smoothPath(tPts);
  body.push(`<path class="dia-edge strong" d="${dA}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(`<path class="dia-edge strong" d="${dT}" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(pathPulse(dA, { dur: 2.4, delay: 0.2 }));
  body.push(pathPulse(dT, { dur: 2.4, delay: 0.6 }));
  // 硬 SLO 上界 w7 + TP 封顶 43.75
  body.push(`<line class="dia-edge dash" x1="${X(7)}" y1="60" x2="${X(7)}" y2="240" style="stroke:var(--seal)"/>`);
  body.push(`<line class="dia-edge dash" x1="80" y1="${YT(43.75)}" x2="${X(7)}" y2="${YT(43.75)}" style="stroke:var(--seal)"/>`);
  body.push(`<circle cx="${X(7)}" cy="${YT(43.75)}" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(X(7), 52, 'w_BE=7（A=1.0 平台右端）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(X(7) - 6, YT(43.75) - 6, 'TP 封顶 43.75', { size: 8, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${X(8)}" cy="${YA(0.9)}" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(X(8) + 6, YA(0.9) - 4, 'A≥0.9 → w8/TP50', { size: 7.5 }));

  body.push(cap(36, 296, '示意网格点（f_MBA 30/50/70/100%）：w_BE 2/4/8/12 → A_on 1/1/0.9/0.643 · TP_BE 12.5/25/50/75', { mono: true, size: 8.5 }));
  body.push(cap(36, 314, '4→8 之间还有 5/6/7 三个满达标点 —— 不可从 off-grid 表格泛化「只有 ≤4 满 SLO」（平台区 w_BE<7 被 7 支配：同达标率、更高离线吞吐）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 338, '工程选点：A_on≥0.99 → w_BE 上界 7，TP_BE = min(7/16,1)×100 = 43.75；A_on≥0.9（容忍 10% 违约）→ w_BE=8，TP 50', { size: 9.5 }));
  body.push(cap(36, 356, '单调非严格：w_BE≤7 平台区 A_on≡1.0 平坦；前沿从平台右端 w_BE=7 起算（再增 A_on 不增、再减 TP_BE 不增，无同时改进方向）', { size: 9.5 }));
  body.push(cap(36, 374, '两旋钮分工不对称：在线链（式 3-4）只含 w_BE（miss）、不含 f_MBA —— 脊负载假设在线 working set 装得下；若在线带宽敏感，MBA 也经通道 3 拖慢在线', { size: 9 }));
  body.push(cap(36, 392, '与 1.2 §7 GPU 共享「隔离强度 vs 统计复用收益反向」同构：MIG 物理切片换四重隔离、代价显存搁浅；CAT/MBA way/带宽隔离换在线 SLO、代价离线饿', { size: 9 }));
  body.push(cap(36, 410, '教学模型（min 吞吐 + 线性延迟惩罚），非实测；实测干扰-延迟关系由 CPI/PSI 检测（§8）标定，模型给结构与方向', { size: 9 }));
  return scene(720, 428, body, { label: '干扰利用率单调权衡命题 3：A_on 对 w_BE 非增 TP_BE 非减，Pareto 前沿；full-grid 扫描 w_BE 0 到 16，A_on 等于 1 平台延续到 w_BE 7（w_on 9 m 0.25 L 15 恰触预算），硬 SLO A_on 大于等于 0.99 的 w_BE 上界是 7 非 4，离线吞吐封顶 min 7 除 16 乘 100 等于 43.75；A_on 大于等于 0.9 可取 w_BE 8 TP 50；平台区 w_BE 小于 7 被 7 支配，不可从 off-grid 表格泛化只有小于等于 4 满 SLO；与 1.2 GPU 共享隔离换利用率同构' }).svg();
}

/* ============================================================
 * 7.2 §6（afterHeading）— CPU suppress 命题 4 + memory QoS（签名）
 * ============================================================ */
function cpuSuppressMemQos() {
  const UID = 'c7j';
  const body = [];
  body.push(cap(36, 24, 'CPU suppress 在线延迟保护（命题 4，有条件）+ memory QoS：保「在线不超阈值时不被 BE 挤」，不保「在线超阈值时仍达标」', { size: 11, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, 'C_BE = max(0, thr·C_node − D_on) · 脊 C_node=16、thr=0.65 → 阈值 10.4 核（unit 30 px/核）', { mono: true, size: 9 }));
  // 三档条：D_on（ink）+ C_BE（seal），阈值竖线 x462
  const thrX = 150 + 10.4 * 30; // 462
  const cases = [[8, 2.4, 70, 'BE 限 2.4（在线 8 全保）', false], [10, 0.4, 100, 'BE 限 0.4', false], [12, 0, 130, 'BE 压尽 0，在线 12 自身超阈值（反例）', true]];
  cases.forEach(([don, cbe, y, note, hot]) => {
    body.push(cap(140, y + 14, `D_on=${don}`, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-ink" x="150" y="${y}" width="${don * 30}" height="20" rx="3"/>`);
    if (cbe > 0) body.push(`<rect class="dia-bar dia-bar-seal" x="${150 + don * 30}" y="${y}" width="${cbe * 30}" height="20" rx="3"/>`);
    body.push(cap(150 + don * 30 + cbe * 30 + 8, y + 14, note, { size: 8, color: hot ? 'var(--seal-deep)' : undefined }));
  });
  body.push(`<line class="dia-edge dash" x1="${thrX}" y1="64" x2="${thrX}" y2="156" style="stroke:var(--seal)"/>`);
  body.push(cap(thrX, 170, 'thr·C_node = 10.4', { mono: true, size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(cap(36, 192, 'D_on ≤ 10.4：BE 吃「阈值减在线」余量，在线全额保留（BE 先被压）；D_on > 10.4：BE 压到 0 仍不保在线 —— 在线自身争用 suppress 管不了', { size: 9 }));
  body.push(cap(36, 210, '坑：把 suppress 当在线容量万能保险 —— 在线超阈值须扩容/降载（容量账归 8.3），干扰隔离不替代容量规划', { size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 226, w: 316, h: 132, label: 'Memory QoS（memcg 水位）' }));
  body.push(cap(52, 258, 'memory.min/low 保护 · memory.high 节流', { size: 8.5 }));
  body.push(cap(52, 276, 'wmarkRatio 95（异步回收水位）', { size: 8.5 }));
  body.push(cap(52, 294, 'wmarkMinAdj：LS/LSR −25 / BE +50（BE 先回收）', { size: 8.3 }));
  body.push(cap(52, 316, 'redis（LS）+ stress（BE）实测（企业披露）：', { size: 8 }));
  body.push(cap(52, 334, '延迟 51.32→47.25 ms（−7.9%）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 350, '吞吐 149.0→161.9 MB/s（+8.7%）', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 226, w: 316, h: 132, label: 'Memory Evict + suppress policy' }));
  body.push(cap(384, 258, 'memoryEvictThresholdPercent 默认 70', { size: 8.5 }));
  body.push(cap(384, 276, '按 priority 升序 + usage 降序驱逐 BE 至安全水位', { size: 8 }));
  body.push(cap(384, 294, '水位机制兜底（秒级检测）', { size: 8.5 }));
  body.push(cap(384, 316, 'CPU Suppress policy：cpuset（缩 BE 绑核）', { size: 8 }));
  body.push(cap(384, 334, '| cfsQuota（缩 BE cpu.max）', { size: 8 }));
  body.push(cap(384, 350, '建议 CPU Threshold = 超卖 reserved CPU watermark 同值', { size: 7.6 }));

  body.push(cap(36, 380, '在线优先两层（7.1 §6）：调度层 PriorityClass 抢占（prod > batch，recap 2.2）+ 节点层 CPU Suppress 65 / Memory Evict 70', { size: 9.5 }));
  body.push(cap(36, 398, '分级让渡：水位内离线安心吃闲置 → 水位外先抑制（缩 cpuset）再驱逐 → 最后才抢占；不是「离线随时可杀」的粗暴抢占', { size: 9.5 }));
  return scene(720, 416, body, { label: 'CPU suppress 在线延迟保护命题 4 有条件：C_BE 等于 max 0 thr 乘 C_node 减 D_on，脊 16 核 thr 0.65 阈值 10.4，D_on 8 给 BE 2.4 在线全保、D_on 10 给 0.4、D_on 12 大于 10.4 BE 压尽 0 在线自身超阈值是边界反例；suppress 只保在线不超阈值时不被 BE 挤，超阈值须扩容降载归 8.3；memory QoS wmarkRatio 95 wmarkMinAdj LS LSR 负 25 BE 正 50，redis 延迟 51.32 到 47.25 毫秒降 7.9% 吞吐 149 到 161.9 MB/s 升 8.7%；Memory Evict 阈值 70 按 priority 升序 usage 降序驱逐' }).svg();
}

/* ============================================================
 * 7.2 §8（block 2）— 干扰检测-抑制闭环（Koordlet QoS Manager）
 * ============================================================ */
function detectionSuppressionLoop() {
  const UID = 'c7k';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, '干扰检测-抑制闭环（Koordlet QoS Manager）：检测 → 决策 → 抑制 → 验证 —— 把静态配置变成动态反馈', { size: 12, color: 'var(--ink-soft)' }));

  const detect = node({ id: 'detect', x: 36, y: 52, w: 140, h: 64, role: 'data', title: '检测 Perf Collector', sub: 'CPI 升 / PSI pressure', titleSize: 9.5, subSize: 7 });
  const decide = node({ id: 'decide', x: 204, y: 52, w: 140, h: 64, role: 'proj', title: '决策 QoS Manager', sub: '按 priority/QoS 仲裁', titleSize: 9.5, subSize: 7 });
  const suppress = node({ id: 'suppress', x: 372, y: 52, w: 140, h: 64, role: 'attn', title: '抑制', sub: '缩 BE cpuset/驱逐/收紧', titleSize: 9.5, subSize: 7 });
  const verify = node({ id: 'verify', x: 540, y: 52, w: 140, h: 64, role: 'norm', title: '验证', sub: 'CPI/PSI 回落·延迟回预算', titleSize: 9.5, subSize: 6.8 });
  nodes.push(detect, decide, suppress, verify);
  body.push(detect.svg, decide.svg, suppress.svg, verify.svg);
  body.push(edge(detect, decide, { nodes, portFrom: detect.right, portTo: decide.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(decide.left[0], decide.left[1], 1, 0));
  body.push(edge(decide, suppress, { nodes, portFrom: decide.right, portTo: suppress.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(suppress.left[0], suppress.left[1], 1, 0));
  body.push(edge(suppress, verify, { nodes, portFrom: suppress.right, portTo: verify.left, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(verify.left[0], verify.left[1], 1, 0));
  // 反馈回环 verify → detect（下方折线）
  const fb = 'M610 116 V158 H106 V116';
  body.push(`<path class="dia-edge dash" d="${fb}"/>`);
  body.push(arrowHead(106, 116, 0, -1));
  body.push(pathPulse(fb, { dur: 2.0, delay: 0.9 }));
  body.push(cap(358, 174, '在线 SLO 恢复（CPI/PSI 回落 + 在线延迟回预算）→ 反馈', { size: 8.5, anchor: 'middle' }));
  body.push(cap(120, 138, '抑制动作 = §3-6 旋钮（CPU Suppress/Mem Evict/resctrl 收紧 BE way 与 MBA）', { size: 8 }));

  body.push(zone({ x: 36, y: 196, w: 316, h: 124, label: '检测面 CPI + PSI（默认关，按需开）' }));
  body.push(cap(52, 228, 'CPI（perf PMU）：每指令周期数，干扰 → 访存 stall 升 → CPI 升', { size: 7.8 }));
  body.push(cap(52, 246, 'CPI 每 60s 采 10s 窗；PSI（Anolis）每 10s', { size: 8 }));
  body.push(cap(52, 264, 'PSI：CPU/内存/IO 压力停滞时间占比', { size: 8 }));
  body.push(cap(52, 288, '采集开销：Koordlet RSS 341→366 MiB（+25，+7.3%）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 306, 'CPU 0.5→0.6 core（+20%）；节点 sys/user 无显著升', { size: 8 }));
  body.push(zone({ x: 368, y: 196, w: 316, h: 124, label: '预测式抑制（C-Koordinator）+ 时延预算' }));
  body.push(cap(384, 228, 'C-Koordinator：CPI 作干扰度量 + 多维预测', { size: 8 }));
  body.push(cap(384, 246, '干扰预测准确率 >90.3% · RT 改善 16.7-36.1%', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 264, '预测式把检测前移到「事前预测干扰」，压缩暴露窗', { size: 7.8 }));
  body.push(cap(384, 288, '检测周期 10s + 抑制秒级 → ~10s 暴露窗', { size: 8 }));
  body.push(cap(384, 306, '反应式保「持续干扰不累积」，非「瞬时尖峰不发生」', { size: 7.8 }));

  body.push(cap(36, 342, 'SLO 保障结构：「A_on ≥ 目标，代价离线资源受限」—— 选 A_on 目标 0.99 → 反推 w_BE≤7（§5）→ 离线吞吐封顶 43.75', { size: 9.5 }));
  body.push(cap(36, 360, '闭环在负载抖动时把 A_on 拉回目标（动态收紧 BE），非静态配置一次定死；容量侧（request/headroom）归 8.3，干扰侧归本章', { size: 9.5 }));
  body.push(cap(36, 378, '与 3.4 故障检测-恢复闭环同构但对象不同：3.4 治硬件故障（cordon/drain/重启），本章治性能干扰（suppress/evict）—— 干扰不杀节点，只压离线', { size: 9 }));
  return scene(720, 396, body, { label: '干扰检测抑制闭环 Koordlet QoS Manager 四环：检测 Perf Collector CPI 升 PSI pressure 到决策 QoS Manager 按 priority QoS 仲裁到抑制缩 BE cpuset 驱逐 resctrl 收紧到验证 CPI PSI 回落延迟回预算，反馈回环把静态配置变动态反馈；检测面 CPI perf PMU 每 60s 采 10s 窗 PSI Anolis 每 10s 默认关，开销 RSS 341 到 366 MiB CPU 0.5 到 0.6 core；C-Koordinator 预测准确率大于 90.3% RT 改善 16.7 到 36.1% 压缩 10s 暴露窗；SLO 结构选 A_on 0.99 反推 w_BE 小于等于 7 离线封顶 43.75' }).svg();
}

/* ============================================================
 * 7.3 §2（afterHeading）— 利用率指标族三口径 + fleet 聚合（签名）
 * ============================================================ */
function metricFamilyFleet() {
  const UID = 'c7l';
  const body = [];
  body.push(cap(36, 24, '利用率是一族口径：SM activity（时间）/ 容量占用（空间）/ 接口活跃 / 功耗 —— 量纲不同勿混；fleet 卡等权 = busy 占比', { size: 11, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 184, label: '一卡三读数（H100 80GB，教学）' }));
  body.push(cap(52, 80, '容量占用 FB 72/80 GiB', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="52" y="86" width="216" height="14" rx="3"/>`);
  body.push(cap(276, 97, '0.9（字节比）', { mono: true, size: 8 }));
  body.push(cap(52, 122, 'SM activity（1002）', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-seal" x="52" y="128" width="84" height="14" rx="3"/>`);
  body.push(cap(144, 139, '0.35（时间比）', { mono: true, size: 8 }));
  body.push(cap(52, 164, '功耗 350/700 W', { size: 8.5 }));
  body.push(`<rect class="dia-bar dia-bar-warm" x="52" y="170" width="120" height="14" rx="3"/>`);
  body.push(cap(180, 181, '0.5（TDP 占比）', { mono: true, size: 8 }));
  body.push(cap(52, 206, '容量快满但计算大部分空闲 → reclaim 候选（§6）', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(cap(52, 222, '1614 是接口活跃（时间比），非容量占用（坑）', { size: 8 }));

  body.push(zone({ x: 368, y: 44, w: 316, h: 184, label: 'fleet 聚合（命题 1：卡等权 = busy 占比）' }));
  body.push(cap(384, 80, 'ū_fleet = Σ busy GPU·时间 / (n_GPU·Δ)', { mono: true, size: 8.3 }));
  body.push(cap(384, 98, '昼 busy 37478.4 + 夜 32563.2 = 70041.6 GPU·h', { mono: true, size: 7.8 }));
  body.push(cap(384, 116, '总可用 4096×24 = 98304 → ū_fleet = 0.7125', { mono: true, size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 140, '节点等权偏差反例：A 8 卡 0.9 / B 4 卡 0.1', { size: 8 }));
  body.push(cap(384, 158, '节点等权 (0.9+0.1)/2 = 0.5', { mono: true, size: 8 }));
  body.push(cap(384, 176, '卡等权 (8×0.9+4×0.1)/12 = 0.6333', { mono: true, size: 8 }));
  body.push(cap(384, 198, '节点等权低估 13pp —— 异构须按卡（或算力）加权', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 216, '时间加权须均匀采样，不能挑忙时采', { size: 8 }));

  body.push(zone({ x: 36, y: 242, w: 648, h: 100, label: '指标族（field-ID 主键，语义 recap gpu 11.2 §9）' }));
  body.push(cap(52, 280, 'SM activity 1002/1001 · 时间比 · 算力是否真干活', { size: 8 }));
  body.push(cap(368, 280, '容量占用 1627/1625 · 字节比 · 还能装多少权重/KV', { size: 8 }));
  body.push(cap(52, 302, '接口活跃 1005/1614 · 时间比 · 访存是否瓶颈', { size: 8 }));
  body.push(cap(368, 302, '功耗 155/1611 · W/J · 供电散热与能效', { size: 8 }));
  body.push(cap(52, 330, '分配率（allocated/total）是第四个量：测「卡被分出去多少」，不测「分出去的卡干了多少活」—— 差额正是混部/潮汐的空间', { size: 8.3, color: 'var(--seal-deep)' }));

  body.push(cap(36, 362, '分配 ≠ 使用（一手）：MLaaS 实例 SM 中位 0.042 GPU（请求中位 0.5）；ASI 在线推理 SM 中位 6%，分配率 68%→93%（非有效利用率）', { size: 9 }));
  body.push(cap(36, 380, 'P90 ≠ 平均：MLaaS 8-GPU 机 P90 82%（少数满载拉高 P90）；报利用率前三问：时间还是空间？分配还是使用？均值还是分位？', { size: 9 }));
  body.push(cap(36, 398, '利用率 ≠ goodput ≠ MFU：利用率计「忙」，G 计「有效」（→8.2），MFU 计「算力」（FLOPs/峰值，→8.1）；通信 kernel 占 SM 不产 FLOPs', { size: 9.5 }));
  body.push(cap(36, 416, 'ū_fleet 高 ≠ G 高：故障重启期间卡可能仍「忙」（重载/重建连接）但不产出有效训练；busy ⊇ 有效', { size: 9.5 }));
  return scene(720, 434, body, { label: '利用率是一族口径：一卡三读数容量占用 FB 72 除 80 等于 0.9 字节比、SM activity 0.35 时间比、功耗 350 除 700 等于 0.5，容量快满计算空闲是 reclaim 候选，1614 是接口活跃非容量占用；fleet 聚合命题 1 卡等权等于 busy GPU 时间占比，章脊昼 37478.4 夜 32563.2 合计 70041.6 除 98304 等于 0.7125，节点等权反例 A 8 卡 0.9 B 4 卡 0.1 节点等权 0.5 卡等权 0.6333 低估 13pp；指标族 field-ID 主键 SM 1002 容量 1627 1625 接口 1005 1614 功耗 155 1611；分配不等于使用 MLaaS SM 中位 0.042 ASI 6% 分配率 68 到 93；利用率不等于 goodput 不等于 MFU' }).svg();
}

/* ============================================================
 * 7.3 §4（afterHeading）— 潮汐昼夜训推切换（整机粒度，签名）
 * ============================================================ */
function tidalSwitch() {
  const UID = 'c7m';
  const body = [];
  body.push(cap(36, 24, '潮汐调度昼夜训推切换（整机粒度）：昼 08-20 推理 1024 + 训练 3072；夜 20-08 释放 768 卡 → 训练 3840', { size: 11.5, color: 'var(--ink-soft)' }));

  // 时间轴 08:00 → 次日 08:00（x80..660，手绘控字级）
  body.push(cap(225, 70, '昼 12h', { size: 9, anchor: 'middle' }));
  body.push(cap(515, 70, '夜 12h', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="76" width="290" height="10" rx="5"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="370" y="76" width="290" height="10" rx="5"/>`);
  body.push(`<line class="dia-edge strong" x1="80" y1="92" x2="660" y2="92"/>`);
  [[80, '08:00'], [370, '20:00'], [660, '08:00']].forEach(([x, lab]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="87" x2="${x}" y2="97"/>`);
    body.push(cap(x, 110, lab, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(36, 128, '卡归属（章脊 4096 = 推理 1024 + 训练 3072，unit 0.15 px/卡）：', { size: 9.5 }));
  // 昼 bar y136
  body.push(`<rect class="dia-bar dia-bar-ink" x="52" y="136" width="154" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="206" y="136" width="460" height="20" rx="3"/>`);
  body.push(cap(129, 172, '推理 1024（u_GPU=0.5）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(436, 172, '训练 3072（u_GPU=0.85）', { mono: true, size: 8, anchor: 'middle' }));
  // 夜 bar y196
  body.push(`<rect class="dia-bar dia-bar-ink" x="52" y="196" width="38" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="90" y="196" width="576" height="20" rx="3"/>`);
  body.push(cap(71, 232, '推理 256（u_GPU=0.4）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(378, 232, '训练 3840（u_GPU=0.85）', { mono: true, size: 8, anchor: 'middle' }));
  // 释放 768 卡箭头（昼推理右段 → 夜训练）
  const rel = 'M206 156 C260 176 128 178 128 196';
  body.push(`<path class="dia-edge dash" d="${rel}" style="stroke:var(--seal)"/>`);
  body.push(arrowHead(128, 196, 0, 1));
  body.push(pathPulse(rel, { dur: 1.6, delay: 0.4 }));
  body.push(cap(300, 190, '夜间释放 768 卡', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 258, '推理 busy 守恒：夜 1024×0.1×12 = 1228.8 GPU·h = 集中 256×0.4×12 —— busy 总量不变，收益全部来自训练侧新增', { size: 9 }));
  body.push(cap(36, 276, 'ΔB = n_tide·u_train·H = 768×0.85×12 = 7833.6 GPU·h/天（式 4）；假设释放推理负载被剩余卡完全吸收 + 训练队列有 pending 作业填满窗口', { size: 9 }));

  body.push(zone({ x: 36, y: 292, w: 316, h: 100, label: '单机混部（Koordinator）' }));
  body.push(cap(52, 330, 'reclaim 超卖在线 unused，软隔离', { size: 8.5 }));
  body.push(cap(52, 348, '不切卡归属 → 无迁移成本', { size: 8.5 }));
  body.push(cap(52, 366, '但付干扰隔离成本（7.2 权衡）', { size: 8.5 }));
  body.push(cap(52, 384, '切换频繁/窗口短 → 单机混部', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 292, w: 316, h: 100, label: '整机潮汐（Katalyst TideNodePool）' }));
  body.push(cap(384, 330, '节点整机在 online/offline 池间切换，独占', { size: 8.3 }));
  body.push(cap(384, 348, '无混部干扰，但每次切换付迁移成本（§5）', { size: 8.3 }));
  body.push(cap(384, 366, 'HPA/CronHPA 夜间缩推理、释放节点', { size: 8.3 }));
  body.push(cap(384, 384, '干扰敏感/SLO 严 → 整机潮汐', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 412, 'ASI SpotGPU 是潮汐 + 抢占一手实例：HP/LP 两级 + Standby + 抢占成本感知，分配率 68%→93%，午夜空闲 standby 峰值约 10000 GPU-hours', { size: 9 }));
  body.push(cap(36, 430, '坑：「训推共调度」是集群间配额调整（平台层），非单引擎内混跑训推（RL rollout，inference 9.3/training 8.5）；本章潮汐是卡归属切换', { size: 9, color: 'var(--seal-deep)' }));
  return scene(720, 448, body, { label: '潮汐调度昼夜训推切换整机粒度：时间轴昼 08 到 20 夜 20 到 08，昼推理 1024 u_GPU 0.5 训练 3072 u_GPU 0.85，夜 20:00 释放 768 卡推理缩到 256 u_GPU 升到 0.4 训练扩到 3840；推理 busy 守恒夜 1024 乘 0.1 乘 12 等于 1228.8 GPU h 等于集中 256 乘 0.4 乘 12，收益全来自训练侧新增 ΔB 768 乘 0.85 乘 12 等于 7833.6；单机混部软隔离免迁移付干扰成本适合频繁短窗，整机潮汐独占无干扰付迁移成本适合干扰敏感严 SLO；ASI SpotGPU 潮汐加抢占分配率 68 到 93' }).svg();
}

/* ============================================================
 * 7.3 §5（afterHeading）— 潮汐迁移成本三环 + break-even（签名）
 * ============================================================ */
function tidalBreakEven() {
  const UID = 'c7n';
  const body = [];
  body.push(cap(36, 24, '潮汐切换迁移成本账：计划切换先存档再停（丢失约零）—— break-even 窗口 H > 2C_switch/(3600·u_train) = 14.1 min', { size: 11, color: 'var(--ink-soft)' }));

  body.push(cap(36, 52, '收益 ΔB = 7833.6 GPU·h/天 vs 往返成本 n_tide·2C_switch/3600 = 768×0.2 = 153.6 GPU·h/天', { size: 9.5 }));
  body.push(cap(36, 78, '单向 C_switch = δ_ckpt + t_drain + t_reload（式 5，unit 1.5 px/s）：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="88" width="90" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-warm" x="129" y="88" width="90" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-ink" x="222" y="88" width="360" height="20" rx="3"/>`);
  body.push(cap(81, 124, 'δ_ckpt 60s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(174, 124, 't_drain 60s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(402, 124, 't_reload 240s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(592, 102, '= 360s = 6min', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 146, '昼夜一个往返（夜切训练、晨切回推理）付 2C_switch = 720s = 0.2h；货币化 768×0.2×2 = 307.2 USD/天', { size: 9 }));

  body.push(cap(36, 172, '命题 2：净收益为正 ⟺ u_train·H > 2C_switch/3600 → H > 720/(3600×0.85) = 0.2353h = 14.1 min', { mono: true, size: 9 }));
  // H 数轴 0..30 min → x80..640（18.67 px/min）
  const XH = (m) => 80 + 18.667 * m;
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="200" width="${XH(14.1) - 80}" height="14" rx="3" opacity="0.5"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="${XH(14.1)}" y="200" width="${640 - XH(14.1)}" height="14" rx="3" opacity="0.45"/>`);
  body.push(`<line class="dia-edge strong" x1="80" y1="220" x2="640" y2="220"/>`);
  [[0, '0'], [10, '10'], [20, '20'], [30, '30']].forEach(([m, lab]) => {
    body.push(`<line class="dia-edge" x1="${XH(m)}" y1="215" x2="${XH(m)}" y2="225"/>`);
    body.push(cap(XH(m), 238, lab, { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(360, 252, 'H（min，夜间窗口）', { size: 8, anchor: 'middle' }));
  body.push(`<line class="dia-edge dash" x1="${XH(14.1)}" y1="190" x2="${XH(14.1)}" y2="225" style="stroke:var(--seal)"/>`);
  body.push(cap(XH(14.1), 186, 'break-even 14.1min', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${XH(10)}" cy="207" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(XH(10), 196, '10min 谷', { size: 7.5, anchor: 'middle' }));
  body.push(cap(150, 210, '切换开销吃掉收益', { size: 7.5, anchor: 'middle' }));
  body.push(cap(490, 210, '潮汐划算（章脊 12h ≫ 14.1min）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 268, w: 316, h: 100, label: '计划切换（潮汐）' }));
  body.push(cap(52, 306, '先触发 checkpoint 再停作业', { size: 8.5 }));
  body.push(cap(52, 324, '丢失工作约零，只付 δ_ckpt 停顿', { size: 8.5 }));
  body.push(cap(52, 342, '迁移成本比故障恢复低一个量级', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 360, '「计划性重分配」相对「被动容错」的优势', { size: 8 }));
  body.push(zone({ x: 368, y: 268, w: 316, h: 100, label: '意外故障（recap training 7.4）' }));
  body.push(cap(384, 306, '来不及存档，付「上次存档以来丢失工作 + 重启 R」', { size: 7.8 }));
  body.push(cap(384, 324, '丢失工作 + 重启双重成本', { size: 8.5 }));
  body.push(cap(384, 342, '与计划切换不可混算', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 360, 'R 六环分解 recap 3.4', { size: 8 }));

  body.push(cap(36, 388, '命题 2 是 GPU·时间口径 break-even（收益计新增 busy 时间、成本计切换开销时间，同量纲不做货币换算）；忽略 SLO 风险与工程成本，是上界判据', { size: 9 }));
  body.push(cap(36, 406, '真实决策须加 SLO 风险 + 工程成本 K（§7 货币 ROI）；短谷（10min）切换不划算 → 单机混部（免迁移）更合适', { size: 9 }));
  return scene(720, 424, body, { label: '潮汐切换迁移成本账：单向 C_switch 等于 δ_ckpt 60 加 t_drain 60 加 t_reload 240 等于 360s 6min，昼夜往返 2C_switch 720s 0.2h 货币化 768 乘 0.2 乘 2 等于 307.2 USD 每天；命题 2 break-even H 大于 2C_switch 除 3600 乘 u_train 等于 720 除 3060 等于 0.2353h 14.1min，章脊夜窗 12h 远大于 14.1min 潮汐划算，10min 短谷切换开销吃掉收益不该切用单机混部；计划切换先存档丢失约零只付 δ_ckpt 比故障恢复低一个量级，意外故障付丢失工作加重启 R 不可混算' }).svg();
}

/* ============================================================
 * 7.3 §7（afterHeading）— 潮汐 ROI 边际口径 18432 / 净 16124.8（签名）
 * ============================================================ */
function tidalRoiMarginal() {
  const UID = 'c7o';
  const body = [];
  const nodes = [];
  body.push(cap(36, 24, '潮汐 ROI 边际：新增训练需求按 u_train 估（非 fleet 平均）—— 省 18432 / 净 16124.8 USD/天（384 卡，4096→3712）', { size: 11, color: 'var(--ink-soft)' }));

  const dB = node({ id: 'dB', x: 36, y: 50, w: 180, h: 52, role: 'data', title: 'ΔB = 7833.6 GPU·h/天', sub: '新增训练 busy（§5 式 4）', titleSize: 9.5, subSize: 7.5 });
  const rental = node({ id: 'rental', x: 252, y: 50, w: 180, h: 52, role: 'proj', title: 'rental = ΔB/u_train', sub: '= 9216 GPU·h = 384 卡×24h', titleSize: 9.5, subSize: 7.5 });
  const save = node({ id: 'save', x: 468, y: 50, w: 216, h: 52, role: 'attn', title: 'ΔC_tidal = 9216×2 = 18432', sub: 'USD/天（式 7，u_P=2）', titleSize: 9.5, subSize: 7.5 });
  nodes.push(dB, rental, save); body.push(dB.svg, rental.svg, save.svg);
  body.push(edge(dB, rental, { nodes, portFrom: dB.right, portTo: rental.left, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(rental.left[0], rental.left[1], 1, 0));
  body.push(edge(rental, save, { nodes, portFrom: rental.right, portTo: save.left, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(save.left[0], save.left[1], 1, 0));

  body.push(cap(36, 126, '净 ROI = ΔC_tidal − K_switch − K_other = 18432 − 307.2 − 2000 = 16124.8 USD/天', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 144, '卡数基准：省 384 张专用训练卡，card-equivalent fleet 4096 → 3712（fleet 不变，复用非缩容）；固定需求 = 新增训练需求 ΔB（非 §3 的 D）', { size: 9 }));

  body.push(zone({ x: 36, y: 160, w: 648, h: 124, label: '两种误用（均高估节省）' }));
  body.push(cap(52, 198, '误用 fleet 平均 ū_2=0.7921875 除：ΔB·u_P/ū_2 = 19777.1 → 高估 1345.1 USD/天（7.30%）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 216, 'ΔB 既被算成额外服务、又被算成节省（双重计）；纯训练工作被按含低利用率推理的 fleet 平均估值', { size: 8 }));
  body.push(cap(52, 240, '误用总需求 D+ΔB=77875.2 当固定、no-tidal 也按 fleet 平均 ū_1=0.7125（4554 卡 vs 潮汐 4096）：省 21989 —— 同样高估', { size: 8.3 }));
  body.push(cap(52, 258, '新增训练工作在 no-tidal 基线里也被按低 fleet 平均估值；本章采边际口径 18432（与 §5 收益账同口径）', { size: 8 }));
  body.push(cap(52, 280, '关键：新增工作按它所在 tier 的边际成本估 —— 训练工作只在训练卡上跑（u_train=0.85），不按含低利用率推理的 fleet 平均', { size: 8.3, color: 'var(--seal-deep)' }));

  body.push(cap(36, 306, '同构固定需求成本-利用率：C(ū) = D·u_P/ū（式 6，inference 9.1 式 12 利用率改写）—— 利用率越高、所需卡越少、成本越低', { size: 9.5 }));
  body.push(cap(36, 324, '坑：潮汐改 workload mix（卡从低 u_GPU 推理挪到高 u_GPU 训练），式 (6)「同构、同需求」前提已破，须改用边际口径（式 7）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 342, '坑：把企业披露利用率直接换算省卡 ——「ByteDance 23%→60%」是核心集群整体利用率企业口径（含 CPU/GPU 混合、workload 增长、口径未明）', { size: 9 }));
  body.push(cap(36, 360, '非固定需求下纯利用率提升；式 (6)/(7) 换算只在「需求固定、口径一致、同价」假设下成立；企业数字只作方向性一手证据，禁横比', { size: 9 }));
  body.push(cap(36, 384, '三路径：混部（reclaim，干扰 SLO 损失 7.2）/ 共享（MIG/time-slicing/MPS 1.2，碎片 FGD 减未分配至多 49%）/ 弹性（5.2，冷启动 + 冗余 quota）', { size: 9 }));
  body.push(cap(36, 402, '共享可能造碎片：FGD 6200+ 仿真数百 GPU 不可分配；ASI 整卡为主碎片 negligible ——「共享是否值得」取决于 workload 形态，不能一概而论', { size: 9 }));
  return scene(720, 420, body, { label: '潮汐 ROI 边际口径：新增训练 busy ΔB 7833.6 GPU h 每天除以 u_train 0.85 得 rental 9216 GPU h 等于 384 卡乘 24h，乘 u_P 2 得日节省 ΔC_tidal 18432 USD，减 K_switch 307.2 减 K_other 2000 得净 ROI 16124.8 USD 每天；卡数基准省 384 专用训练卡 card-equivalent fleet 4096 到 3712 fleet 本身不变潮汐复用非缩容；误用 fleet 平均 ū_2 0.7921875 除得 19777.1 高估 1345.1 即 7.30%，误用总需求 D 加 ΔB 得 21989 同样高估；新增工作按所在 tier 边际成本估非 fleet 平均；企业披露利用率禁直接换算省卡禁横比' }).svg();
}

/* ============================================================
 * 7.3 §8（afterHeading）— 容量 headroom 四项必要空闲（签名）
 * ============================================================ */
function headroomFourItems() {
  const UID = 'c7p';
  const body = [];
  body.push(cap(36, 24, '容量 headroom：必要空闲 vs 浪费空闲 —— 目标不是把 ū_fleet 推到 1，而是把浪费空闲压到零、把必要空闲留住', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 316, h: 86, label: '排队余量（买 SLO 尾延迟）' }));
  body.push(cap(52, 86, 'ρ_P = 0.72 → 28% 余量（attainment 0.722 < 均值 0.877）', { size: 8 }));
  body.push(cap(52, 104, 'percentile 约束比均值紧 —— 多出的 GPU 为尾延迟买单', { size: 8 }));
  body.push(cap(52, 122, 'recap inference 9.1 §2 三 ρ 上界取最小', { size: 8 }));
  body.push(zone({ x: 368, y: 48, w: 316, h: 86, label: '冗余 quota（买流量摆动 + 故障落点）' }));
  body.push(cap(384, 86, 'u_quota ≤ 0.8 → ≥25% 余量（n_online ≥ 1.25·n_demand）', { size: 7.8 }));
  body.push(cap(384, 104, '既是伸缩缓冲也是故障落点', { size: 8 }));
  body.push(cap(384, 122, 'recap inference 8.5 §5 超 0.8 禁 scale-in', { size: 8 }));
  body.push(zone({ x: 36, y: 146, w: 316, h: 86, label: '故障备机（买坏卡替换、恢复 SLO）' }));
  body.push(cap(52, 184, '备机池容量（8.2 §7：G≥95% 须 8 节点）', { size: 8.3 }));
  body.push(cap(52, 202, '期望占用是均值，SLO 要的是尾', { size: 8 }));
  body.push(cap(52, 220, '备机非「利用率浪费」：买 R_eff 不暴涨', { size: 8 }));
  body.push(zone({ x: 368, y: 146, w: 316, h: 86, label: '潮汐缓冲（买切换不切满、回切库存）' }));
  body.push(cap(384, 184, 'Katalyst reserve offline 25% / online 10%', { size: 8.3 }));
  body.push(cap(384, 202, '切换不切满，留缓冲（§4 潮汐）', { size: 8 }));
  body.push(cap(384, 220, 'headroom 买的是时间（8.3 采购窗口）', { size: 8 }));

  body.push(cap(36, 254, '必要空闲：为 SLO/可用性/切换缓冲保留、不可被 reclaim 的容量；浪费空闲：超出必要 headroom、可被混部/潮汐/共享填掉的空闲', { size: 9.5 }));
  body.push(cap(36, 272, 'ASI 明确把 headroom 列为「高需求 ≠ 高有效利用率」的原因之一 —— headroom 是结构性必要空闲，不是调度失误', { size: 9.5 }));
  body.push(cap(36, 298, '容量构成示意：', { size: 9 }));
  body.push(`<rect class="dia-bar dia-bar-ink" x="36" y="306" width="324" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-seal" x="360" y="306" width="194" height="20" rx="3"/>`);
  body.push(`<rect class="dia-bar dia-bar-soft" x="554" y="306" width="130" height="20" rx="3"/>`);
  body.push(cap(198, 342, '有效推进', { size: 8, anchor: 'middle' }));
  body.push(cap(457, 342, '必要空闲（留住）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(619, 342, '浪费空闲（压到零）', { size: 8, anchor: 'middle' }));

  body.push(cap(36, 368, '边界：本章只立 headroom 结构与口径；fleet 级容量聚合（多作业峰值叠加 vs 统计复用）、TCO 分解与采购决策归 8.3，备机池容量与恢复 SLO 归 8.2', { size: 9 }));
  body.push(cap(36, 386, '利用率优化目标：把浪费空闲压到零、把必要空闲留住 —— 不是把 ū_fleet 推到 1（推到 1 即违约 SLO/可用性）', { size: 9.5, color: 'var(--seal-deep)' }));
  return scene(720, 404, body, { label: '容量 headroom 四项必要空闲：排队余量 ρ_P 0.72 给 28% 余量 attainment 0.722 小于均值 0.877 percentile 约束更紧 recap inference 9.1；冗余 quota u_quota 小于等于 0.8 给大于等于 25% 余量既是伸缩缓冲也是故障落点 recap inference 8.5；故障备机买坏卡替换恢复 SLO 8.2 G 大于等于 95% 须 8 节点期望是均值 SLO 要尾；潮汐缓冲 Katalyst reserve offline 25 online 10 切换不切满；必要空闲不可 reclaim 浪费空闲可填，目标压浪费空闲到零留必要空闲非推 ū_fleet 到 1' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    replacesBlock: 0,
    title: '在线昼夜摆动 + 离线填谷：混部收益来自级差（离线吃在线闲置，非在线份额）',
    svg: diurnalFill,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 3\. /,
    title: 'Koordinator QoS 五类 SYSTEM/LSE/LSR/LS/BE + batch/mid 扩展资源（ColocationProfile webhook）',
    svg: qosFiveClasses,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 4\. /,
    title: 'reclaim 资源流：(1−u_CPU)·C_cap·s_safe=48 核 ↔ 实现式 limit−reservation · 命题 1 守恒（承诺 128>96，物理 68≤96）',
    svg: reclaimFlow,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 5\. /,
    title: 'Katalyst 对照：动态超卖比放大 allocatable（配 2.5 实算 1.54）· QRM 需 enhanced K8S · 整机 Tidal 独占',
    svg: katalystContrast,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 7\. /,
    title: '混部利用率账：节点 20.8%→70.8%（3.4×）· 一手数字六组各带口径禁横比（分配率≠利用率）',
    svg: utilizationCaliber,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 0,
    title: '混部干扰五通道 + 隔离原语：cgroup 限量（时间/字节/IO）· RDT 限硬件 QoS（way/带宽）互补正交',
    svg: interferenceChannels,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 3\. /,
    title: 'CAT 容量 way 守恒：12+4=16（CBM 0x0fff/0xf000）· miss m=max(0,1−K/ω) BE 0.75/在线 0',
    svg: catWayConservation,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 1,
    title: 'CAT-MBA 经 miss 率耦合：CAT 定需求（75）MBA 定供给（8×0.5×10=40 GB/s）· 每核节流非全局帽',
    svg: catMbaCoupling,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 5\. /,
    title: '干扰-利用率 Pareto（命题 3）：full-grid 硬 SLO（A_on≥0.99）w_BE≤7 → TP 封顶 43.75（非 4）',
    svg: paretoTradeoff,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 6\. /,
    title: 'CPU suppress 命题 4（有条件：D_on≤10.4 保在线）+ memory QoS（redis −7.9%/+8.7%）',
    svg: cpuSuppressMemQos,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 2,
    title: '干扰检测-抑制闭环：CPI/PSI→QoS Manager→suppress/evict/resctrl→验证 · C-Koordinator 预测 >90.3%',
    svg: detectionSuppressionLoop,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 2\. /,
    title: '利用率指标族三口径（SM/容量/接口/功耗）+ fleet 卡等权聚合 0.7125（节点等权偏差 0.5 vs 0.6333）',
    svg: metricFamilyFleet,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 4\. /,
    title: '潮汐昼夜训推切换：昼 08-20 夜 20-08 释放 768 卡（推理 1024→256，训练 3072→3840）· busy 守恒 1228.8',
    svg: tidalSwitch,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 5\. /,
    title: '潮汐迁移成本三环（δ_ckpt+t_drain+t_reload=360s）· break-even H>14.1 min · 计划切换≠故障',
    svg: tidalBreakEven,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 7\. /,
    title: '潮汐 ROI 边际口径：省 18432 / 净 16124.8 USD/天（384 卡，fleet 4096→3712 card-equiv，非 19777.1）',
    svg: tidalRoiMarginal,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 8\. /,
    title: '容量 headroom 四项必要空闲：排队 28% + 冗余 25% + 备机 + 潮汐缓冲（压浪费空闲、留必要空闲）',
    svg: headroomFourItems,
  },
];