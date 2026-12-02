// cluster P10（10-production-integration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow 软阴影、
// 左名/右指标双栏扫读、暖→冷 ramp、朱砂强调代价/陷阱、sig-bar 生长条、缓动 SMIL 脉冲、设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。kit edge 显式 portFrom 避端口变异穿卡。
// 彩色描边用 inline style（.dia-edge CSS stroke 会覆盖 stroke presentation attribute）。
// 图内文字讲人话：标签/注记用日常描述，数字保留；比例条一律带尺度注（px/单位）。
// census（无语言围栏 0 计）：10.1 block0 wiring 全景 / block1 接口闭环五段 / block2 故障联动时序 / block3 RL 联动闭环 / block4 组件依赖图。
//   10.2 三套架构 wiring 在 ```text 带语言围栏、10.3 层边界/MultiKueue 在 ```text → 管线逐字保留代码面板（非 census 块），
//   矢量签名全走 afterHeading 补全；10.2 yaml 教学配置带语言豁免。
// 签名插入：10.1 §4.2 弹性闭环 / §5.1 串联吞吐瓶颈 / §6 最终一致；
//           10.2 §1 三套架构几何 / §2 训练集群 / §3 RL 集群 / §4 serving 集群 / §5 资源与成本 / §6 SLO 分解 / §7 验证清单；
//           10.3 §1 层边界 / §2 MultiKueue gang 碎片 / §3 四条演进线 / §4 选型两步。

import { scene, node, edge, zone, cap as kitCap, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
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

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 双栏扫读行卡：左名/左注、右指标/右注
const dualRow = (UID, g, x, y, w, h, stroke, name, sub, right, rsub, hot = false) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="12.5">${name}</text>`);
  out.push(`<text class="dia-sub" x="${x + 16}" y="${y + 40}" font-size="9">${sub}</text>`);
  out.push(`<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="11" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${right}</text>`);
  out.push(`<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${rsub}</text>`);
  return out.join('');
};

// 朱砂 callout 盒（取代密集 monospace dump）
const sealBox = (x, y, w, h) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`;

// 居中题+注的渐变卡
const titleCard = (UID, g, x, y, w, h, stroke, title, sub, tsize = 11, ssize = 8.5, tcolor) => {
  const out = [gradCard(UID, g, x, y, w, h, stroke)];
  out.push(`<text class="dia-title" x="${x + w / 2}" y="${y + (sub ? h / 2 - 4 : h / 2 + 5)}" text-anchor="middle" font-size="${tsize}"${tcolor ? ` fill="${tcolor}" style="fill:${tcolor}"` : ''}>${title}</text>`);
  if (sub) out.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 16}" text-anchor="middle" font-size="${ssize}">${sub}</text>`);
  return out.join('');
};

/* ============================================================
 * 10.1 §2（block 0）— 控制面/数据面 wiring 全景（apiserver hub，不点对点）
 * ============================================================ */
function wiringPanorama() {
  const UID = 'c10a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['hub', '#ecf0f6', '#dfe6ef'], ['ctl', '#f4f0e3', '#ece4d0'], ['obs', '#ecf2ec', '#dfe9df'], ['warn', '#f8ebe6', '#f1d8cf'], ['dp', '#f3f1ea', '#e7e3d8']]));
  body.push(cap(36, 26, '集群组件接线全景：控制面经 apiserver/etcd 间接联动，不点对点直连；数据面只执行、不决策', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 232, label: '控制面（决策 / 元数据 / reconcile）' }));
  body.push(titleCard(UID, 'dp', 52, 76, 110, 44, '#c6c0af', 'etcd', 'desired state', 11, 8.5));
  body.push(titleCard(UID, 'hub', 202, 76, 160, 44, '#aebcd2', 'kube-apiserver', '唯一入口 · watch/写', 11, 8.5));
  const etcd = { id: 'etcd', x: 52, y: 76, w: 110, h: 44, right: [162, 98], left: [52, 98], top: [107, 76], bottom: [107, 120] };
  const ap = { id: 'ap', x: 202, y: 76, w: 160, h: 44, right: [362, 98], left: [202, 98], top: [282, 76], bottom: [282, 120] };
  nodes.push(etcd, ap);
  body.push(edge(etcd, ap, { nodes, portFrom: etcd.right, portTo: ap.left, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: 'ea' }));
  body.push(arrowHead(ap.left[0], ap.left[1], 1, 0));
  body.push(arrowHead(etcd.right[0], etcd.right[1], -1, 0));

  const comps = [
    ['sch', 52, 118, 'kube-scheduler', '绑定决策', 'ctl'],
    ['vol', 182, 124, 'Volcano/Kueue', 'gang/配额准入', 'ctl'],
    ['trn', 318, 132, 'Training Op/JobSet', '作业编排', 'ctl'],
    ['ray', 462, 104, 'KubeRay', 'RayCluster', 'ctl'],
    ['srv', 578, 106, 'KServe/Gateway', '+EPP 路由', 'ctl'],
  ];
  comps.forEach(([id, x, w, title, sub, g], i) => {
    body.push(titleCard(UID, g, x, 150, w, 48, '#c6c0af', title, sub, 9.5, 8.5));
    const n = { id, x, y: 150, w, h: 48, right: [x + w, 174], left: [x, 174], top: [x + w / 2, 150], bottom: [x + w / 2, 198] };
    nodes.push(n);
    body.push(edge(ap, n, { nodes, portFrom: ap.bottom, portTo: n.top, pulse: true, dur: 1.0, delay: 0.2 + i * 0.25, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
  });

  body.push(titleCard(UID, 'obs', 52, 214, 130, 40, '#a9bfa9', 'DCGM exporter', '搬 metrics（8.1）', 9.5, 8));
  body.push(titleCard(UID, 'ctl', 212, 214, 130, 40, '#cbb98d', 'Prometheus', '告警 → KEDA/HPA', 9.5, 8));
  body.push(titleCard(UID, 'warn', 372, 214, 150, 40, '#cf9d92', 'NVSentinel/NPD', 'cordon/drain（3.4）', 9.5, 8));
  const exp = { id: 'exp', x: 52, y: 214, w: 130, h: 40, right: [182, 234], left: [52, 234], top: [117, 214], bottom: [117, 254] };
  const prom = { id: 'prom', x: 212, y: 214, w: 130, h: 40, right: [342, 234], left: [212, 234], top: [277, 214], bottom: [277, 254] };
  nodes.push(exp, prom);
  body.push(edge(exp, prom, { nodes, portFrom: exp.right, portTo: prom.left, pulse: true, dur: 1.0, delay: 1.5, uid: UID, eid: 'op' }));
  body.push(arrowHead(prom.left[0], prom.left[1], 1, 0));
  body.push(cap(540, 228, '观测面：exporter 搬 metrics', { size: 9 }));
  body.push(cap(540, 244, '治理面：NVSentinel 直连 DCGM', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(540, 260, 'health poll 15s，非 exporter', { size: 9, color: 'var(--seal-deep)' }));

  // 跨面接口（zone 边界间的短箭头）
  body.push(edge([112, 300], [112, 276], { pulse: true, dur: 0.9, delay: 1.8, uid: UID, eid: 'x0' }));
  body.push(arrowHead(112, 276, 0, -1));
  body.push(cap(120, 292, 'allocatable PATCH', { size: 8.5 }));
  body.push(edge([252, 276], [252, 300], { pulse: true, dur: 0.9, delay: 2.0, uid: UID, eid: 'x1' }));
  body.push(arrowHead(252, 300, 0, 1));
  body.push(cap(260, 292, 'bind / PodSpec', { size: 8.5 }));
  body.push(edge([609, 276], [609, 300], { pulse: true, dur: 0.9, delay: 2.2, uid: UID, eid: 'x2' }));
  body.push(arrowHead(609, 300, 0, 1));
  body.push(cap(617, 292, 'endpoint', { size: 8.5 }));

  body.push(zone({ x: 36, y: 300, w: 648, h: 104, label: '数据面（执行 / 载荷）' }));
  const dp = [
    ['dpl', 52, 124, 'device plugin', '健康通告（1.1）'],
    ['kl', 206, 104, 'kubelet', 'CRI'],
    ['rt', 340, 150, 'container runtime', 'gVisor/Kata/FC（9.x）'],
    ['gpu', 520, 164, 'GPU / 引擎 / 沙箱', '载荷执行'],
  ];
  const dnodes = [];
  dp.forEach(([id, x, w, title, sub], i) => {
    body.push(titleCard(UID, i === 3 ? 'warn' : 'dp', x, 330, w, 44, i === 3 ? '#cf9d92' : '#c6c0af', title, sub, 9.5, 8));
    const n = { id, x, y: 330, w, h: 44, right: [x + w, 352], left: [x, 352], top: [x + w / 2, 330], bottom: [x + w / 2, 374] };
    dnodes.push(n); nodes.push(n);
    if (i > 0) {
      const a = dnodes[i - 1];
      body.push(edge(a, n, { nodes, portFrom: a.right, portTo: n.left, pulse: true, dur: 0.9, delay: 2.4 + i * 0.2, uid: UID, eid: `d${i}` }));
      body.push(arrowHead(n.left[0], n.left[1], 1, 0));
    }
  });
  body.push(cap(52, 392, 'GPU Operator（1.4）：驱动 / toolkit / DCGM 部署 · 每节点 DaemonSet', { size: 9 }));

  body.push(cap(36, 424, '结构线①：所有控制面组件经 apiserver 接线 —— scheduler 读 node allocatable（device plugin ListAndWatch PATCH 上去）', { size: 9.5 }));
  body.push(cap(36, 440, 'NVSentinel cordon 写 node 对象，JobSet watch 到再触发 restart —— 组件经共享 etcd 状态间接联动，而非 RPC 直连', { size: 9.5 }));
  body.push(cap(36, 456, '结构线②：数据面只接收指令、不参与决策；控制面故障不直接杀数据面（§5.2）—— 纵向链即五段接口闭环的组件骨架（§3）', { size: 9.5 }));
  return scene(720, 470, body, { label: '集群组件接线全景控制面数据面分层：控制面 etcd desired state 与 kube-apiserver 唯一入口 watch 写双向，apiserver 扇出 kube-scheduler 绑定决策 Volcano Kueue gang 配额准入 Training Operator JobSet 作业编排 KubeRay RayCluster KServe Gateway EPP 路由；观测面 DCGM exporter 搬 metrics 到 Prometheus 告警 KEDA HPA，治理面 NVSentinel NPD cordon drain 直连 DCGM health poll 15s 非 exporter 两条接线混用接错；跨面 allocatable PATCH 上行 bind PodSpec 下行 endpoint 下行；数据面 device plugin 健康通告到 kubelet CRI 到 container runtime gVisor Kata FC 到 GPU 引擎沙箱，GPU Operator 驱动 toolkit DCGM 部署 DaemonSet；所有控制面经 apiserver 间接联动不点对点，数据面只执行不决策，控制面故障不杀数据面' }).svg();
}

/* ============================================================
 * 10.1 §3（block 1）— 接口数据流闭环（五段，CRD+watch+reconcile）
 * ============================================================ */
function interfaceLoop() {
  const UID = 'c10b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['s1', '#f3f1ea', '#e7e3d8'], ['s2', '#ecf0f6', '#dfe6ef'], ['s3', '#f8ebe6', '#f1d8cf'], ['s4', '#ecf2ec', '#dfe9df'], ['s5', '#f5efe2', '#ece4d0']]));
  body.push(cap(36, 26, '接口数据流闭环（五段）：CRD + watch + reconcile 是通用接线范式，控制面经 etcd 间接联动', { size: 12, color: 'var(--ink-soft)' }));

  const seg = [
    ['s1', 36, 56, '① 资源分配', 'device plugin→kubelet', 's1', '#c6c0af'],
    ['s2', 222, 56, '② 作业编排', 'JobSet/KubeRay→scheduler', 's2', '#aebcd2'],
    ['s3', 408, 56, '③ 服务路由', 'Gateway→EPP→endpoint', 's3', '#cf9d92'],
    ['s4', 408, 176, '④ 监控告警', 'DCGM exporter→Prometheus', 's4', '#a9bfa9'],
    ['s5', 222, 176, '⑤ 故障恢复', 'NPD/NVSentinel→cordon/drain', 's5', '#cbb98d'],
  ];
  const sn = {};
  seg.forEach(([id, x, y, title, sub, g, stroke]) => {
    body.push(titleCard(UID, g, x, y, 150, 56, stroke, title, sub, 11, 8));
    sn[id] = { id, x, y, w: 150, h: 56, right: [x + 150, y + 28], left: [x, y + 28], top: [x + 75, y], bottom: [x + 75, y + 56] };
    nodes.push(sn[id]);
  });
  body.push(cap(36, 48, 'Allocate gRPC + CDI 注入', { size: 8.5 }));
  body.push(cap(222, 48, 'CRD watch + bind + PodSpec', { size: 8.5 }));
  body.push(cap(408, 48, 'ext_proc gRPC 双向流', { size: 8.5 }));
  body.push(cap(408, 248, 'PromQL scrape + alert rule', { size: 8.5 }));
  body.push(cap(222, 248, 'node condition + CEL + maintenance CR', { size: 8.5 }));
  [[sn.s1, sn.s2, 0], [sn.s2, sn.s3, 0.3]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(edge(sn.s3, sn.s4, { nodes, portFrom: sn.s3.bottom, portTo: sn.s4.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'v' }));
  body.push(arrowHead(sn.s4.top[0], sn.s4.top[1], 0, 1));
  body.push(cap(491, 166, 'metrics', { size: 8.5 }));
  body.push(edge(sn.s4, sn.s5, { nodes, portFrom: sn.s4.left, portTo: sn.s5.right, pulse: true, dur: 1.0, delay: 0.9, uid: UID, eid: 'h' }));
  body.push(arrowHead(sn.s5.right[0], sn.s5.right[1], -1, 0));
  body.push(cap(386, 196, 'alert', { size: 8.5, anchor: 'middle' }));
  const back = 'M222 204 H111 V112';
  body.push(`<path class="dia-edge" d="${back}"/>`);
  body.push(arrowHead(111, 112, 0, -1));
  body.push(easePulse(back, 1.2, 2.0));
  body.push(cap(166, 198, 'cordon/drain', { size: 8.5, anchor: 'middle' }));
  body.push(edge([297, 176], [297, 112], { pulse: true, dur: 0.9, delay: 1.5, uid: UID, eid: 'r' }));
  body.push(arrowHead(297, 112, 0, -1));
  body.push(cap(305, 146, 'restart→checkpoint→rendezvous→回②', { size: 8.5 }));

  body.push(zone({ x: 36, y: 268, w: 316, h: 104, label: '两个接口细节（正确性边界）' }));
  body.push(cap(52, 300, 'GIE EPP：x-gateway-destination-endpoint header', { size: 8.5 }));
  body.push(cap(52, 318, '与 dynamic_metadata 须一致，否则 503/429（6.1）', { size: 8.5 }));
  body.push(cap(52, 336, 'NVSentinel 直连 DCGM standalone（dcgm.enabled=true）', { size: 8.5 }));
  body.push(cap(52, 354, '非 dcgm-exporter —— 观测/治理两条接线，混用接错', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 268, w: 316, h: 104, label: 'CRD + watch + reconcile（通用范式）' }));
  body.push(cap(384, 300, 'desired state 写进 etcd（spec.replicas）', { size: 9 }));
  body.push(cap(384, 318, 'controller informer watch → reconcile 驱动收敛', { size: 9 }));
  body.push(cap(384, 336, 'status 写回 etcd 供下游 watch', { size: 9 }));
  body.push(cap(384, 354, '无强一致事务，最终一致（§6）；中间态合法', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 394, '五段载荷：设备节点/env/mount → desired replicas/角色拓扑 → endpoint header → field-ID 指标族 → NodeCondition/GPUReset', { size: 9 }));
  body.push(cap(36, 412, '闭环经 JobSet restart → checkpoint 加载（3.3）→ rendezvous 重建（3.2）回到② —— 故障恢复是新一轮编排的开始', { size: 9 }));
  return scene(720, 428, body, { label: '接口数据流闭环五段控制面经 etcd 间接联动：①资源分配 device plugin 到 kubelet Allocate gRPC CDI 注入，②作业编排 JobSet KubeRay 到 scheduler CRD watch bind PodSpec，③服务路由 Gateway EPP endpoint ext_proc gRPC 双向流，④监控告警 DCGM exporter Prometheus PromQL scrape alert rule，⑤故障恢复 NPD NVSentinel cordon drain node condition CEL maintenance CR；metrics 到 alert 到 cordon drain 回①，JobSet restart checkpoint 加载 rendezvous 重建回②；EPP x-gateway-destination-endpoint header 与 dynamic metadata 一致否则 503 429，NVSentinel 直连 DCGM standalone 非 exporter 观测治理两条接线；CRD watch reconcile 通用范式 desired 写 etcd status 写回供下游 watch 最终一致中间态合法' }).svg();
}

/* ============================================================
 * 10.1 §4.1（block 2）— 故障联动时序（R 六环 → 组件映射，295s）
 * ============================================================ */
function faultChain() {
  const UID = 'c10c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['n1', '#f3f1ea', '#e7e3d8'], ['n2', '#ecf0f6', '#dfe6ef'], ['n3', '#f8ebe6', '#f1d8cf'], ['n4', '#f0f0f4', '#e4e4ec'], ['n5', '#f5efe2', '#ece4d0'], ['n6', '#ecf2ec', '#dfe9df']]));
  body.push(cap(36, 26, '故障联动时序（R 六环 → 组件映射）：R = 295s ≈ 4.9min（教学六环 15/30/60/120/10/60），R/MTBF = 2.95%', { size: 11.5, color: 'var(--ink-soft)' }));

  const ring = [
    ['n1', 36, 56, 'DCGM/NVSentinel', 'R_detect=15s · health poll', 'n1', '#c6c0af'],
    ['n2', 222, 56, 'flight recorder/XID 154', 'R_locate=30s · 定界', 'n2', '#aebcd2'],
    ['n3', 408, 56, 'fault quarantine', 'R_isolate=60s · CEL cordon+熔断', 'n3', '#cf9d92'],
    ['n4', 408, 156, 'node drainer+JobSet', 'R_replace=120s · allow-completion', 'n4', '#b6b6c4'],
    ['n5', 222, 156, 'checkpoint 加载', 'R_reload=10s（3.3）', 'n5', '#cbb98d'],
    ['n6', 36, 156, 'rendezvous 重建', 'R_rebuild=60s · NCCL（3.2）', 'n6', '#a9bfa9'],
  ];
  const rn = {};
  ring.forEach(([id, x, y, title, sub, g, stroke]) => {
    body.push(titleCard(UID, g, x, y, 150, 56, stroke, title, sub, 9.5, 8));
    rn[id] = { id, x, y, w: 150, h: 56, right: [x + 150, y + 28], left: [x, y + 28], top: [x + 75, y], bottom: [x + 75, y + 56] };
    nodes.push(rn[id]);
  });
  [[rn.n1, rn.n2, 0], [rn.n2, rn.n3, 0.3]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(edge(rn.n3, rn.n4, { nodes, portFrom: rn.n3.bottom, portTo: rn.n4.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'v' }));
  body.push(arrowHead(rn.n4.top[0], rn.n4.top[1], 0, 1));
  body.push(cap(566, 132, 'maintenance CR：', { size: 8.5 }));
  body.push(cap(566, 146, 'GPUReset 秒级/reboot 分钟级', { size: 8.5 }));
  [[rn.n4, rn.n5, 0.9], [rn.n5, rn.n6, 1.2]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.left, portTo: b.right, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(b.right[0], b.right[1], -1, 0));
  });

  body.push(cap(36, 232, 'R 六环时间分配（教学，3.4 式 (2)；条宽 ∝ 秒，2.2 px/s）：', { size: 9.5 }));
  const segs = [[33, '#181b20', 'detect 15'], [66, '#c4503f', 'locate 30'], [132, '#c9c4b8', 'isolate 60'], [264, '#cbb98d', 'replace 120'], [22, '#181b20', 'reload 10'], [132, '#c4503f', 'rebuild 60']];
  let sx = 36;
  segs.forEach(([w, fill, lab], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${sx}" y="240" width="${w}" height="18" rx="3" fill="${fill}" opacity="${fill === '#c4503f' ? 0.8 : 1}"/>`);
    body.push(cap(sx + w / 2, 272, lab, { mono: true, size: 8, anchor: 'middle' }));
    sx += w;
  });

  body.push(zone({ x: 36, y: 288, w: 316, h: 96, label: '编排时序正确性边界（3.4 已讲）' }));
  body.push(cap(52, 320, 'drain 前须等 checkpoint upload 完成（allow-completion）', { size: 8.5 }));
  body.push(cap(52, 338, '否则丢档；熔断防大规模误隔离', { size: 8.5 }));
  body.push(cap(52, 356, '（5min 窗 cordon 达 50% 节点跳闸）', { size: 8.5 }));
  body.push(cap(52, 372, 'NVSentinel Helm 渐进开启 quarantine/drain/remediation', { size: 8 }));
  body.push(zone({ x: 368, y: 288, w: 316, h: 96, label: '速率受最慢组件限（§5）' }));
  body.push(cap(384, 320, 'R_replace 环：JobSet 创建 290 pods/s（@15k 节点）', { size: 8.5 }));
  body.push(cap(384, 338, '但 kube-scheduler 绑定 qps 50 → ~70 pods/s', { size: 8.5 }));
  body.push(cap(384, 356, '串联 min(290,70)=70 → 2048 Pod 下界 29.3s', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 372, '创建快 ≠ 绑定快（§5.1 命题 1）', { size: 8.5 }));

  body.push(cap(36, 406, 'R/MTBF = 295/10⁴ = 2.95%、2R/T* ≈ 7.6（R 主导故障损失，3.4 式 (3)）；fleet n_GPU=16384 / n_node=2048（每节点 8 卡）', { size: 9 }));
  body.push(cap(36, 424, '环→组件：detect=DCGM/NVSentinel poll · locate=flight recorder+XID 154 · isolate=cordon/drain', { size: 8.5 }));
  body.push(cap(36, 440, 'replace=scheduler+JobSet · reload=checkpoint 存储（3.3）· rebuild=rendezvous+NCCL（3.2）', { size: 8.5 }));
  return scene(720, 456, body, { label: '故障联动时序 R 六环组件映射：DCGM NVSentinel health poll R_detect 15s 到 flight recorder XID 154 定界 R_locate 30s 到 fault quarantine CEL cordon 熔断 R_isolate 60s，maintenance CR GPUReset 秒级 reboot 分钟级，node drainer JobSet allow-completion R_replace 120s 到 checkpoint 加载 R_reload 10s 到 rendezvous 重建 NCCL R_rebuild 60s；R 等于 295s 约 4.9min 教学六环 15 30 60 120 10 60，R 除 MTBF 2.95% 2R 除 T 星约 7.6 R 主导故障损失；drain 前等 checkpoint upload 否则丢档，熔断 5min 窗 cordon 50% 跳闸，NVSentinel Helm 渐进开启；JobSet 创建 290 pods/s 但 scheduler 绑定 qps 50 约 70，串联 min 70 2048 Pod 下界 29.3s 创建快不等于绑定快' }).svg();
}

/* ============================================================
 * 10.1 §4.3（block 3）— RL 联动闭环（rollout→reward→sandbox→train→weight sync）
 * ============================================================ */
function rlLoop() {
  const UID = 'c10d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['roll', '#f8ebe6', '#f1d8cf'], ['buf', '#f3f1ea', '#e7e3d8'], ['rew', '#ecf0f6', '#dfe6ef'], ['sbx', '#f5efe2', '#ece4d0'], ['trn', '#ecf2ec', '#dfe9df'], ['ws', '#f0f0f4', '#e4e4ec']]));
  body.push(cap(36, 26, 'RL 联动闭环：rollout → reward → sandbox → train → weight sync；闭环吞吐 = min(r_roll, r_rew, r_train)（4.4 §6）', { size: 11.5, color: 'var(--ink-soft)' }));

  const loop = [
    ['roll', 36, 56, 150, 'rollout 引擎池', '生成轨迹（GPU）', 'roll', '#cf9d92'],
    ['buf', 246, 56, 160, 'replay buffer', 'TransferQueue tag/value', 'buf', '#c6c0af'],
    ['rew', 466, 56, 150, 'reward 服务', 'RM GPU/规则 CPU/沙箱 CPU', 'rew', '#aebcd2'],
    ['sbx', 466, 164, 150, 'SandboxFusion 沙箱', '远程 CPU 池（9.3）', 'sbx', '#cbb98d'],
    ['trn', 246, 164, 160, 'trainer 训练池', '消费就绪 batch', 'trn', '#a9bfa9'],
    ['ws', 36, 164, 150, 'weight sync 广播', '4.3 · wake/sleep 触发', 'ws', '#b6b6c4'],
  ];
  const ln = {};
  loop.forEach(([id, x, y, w, title, sub, g, stroke]) => {
    body.push(titleCard(UID, g, x, y, w, 56, stroke, title, sub, 10, 8));
    ln[id] = { id, x, y, w, h: 56, right: [x + w, y + 28], left: [x, y + 28], top: [x + w / 2, y], bottom: [x + w / 2, y + 56] };
    nodes.push(ln[id]);
  });
  [[ln.roll, ln.buf, 0, '轨迹'], [ln.buf, ln.rew, 0.3, '采就绪 batch']].forEach(([a, b, dl, lab], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `t${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    body.push(cap((a.right[0] + b.left[0]) / 2, 66, lab, { size: 8, anchor: 'middle' }));
  });
  body.push(edge(ln.rew, ln.sbx, { nodes, portFrom: ln.rew.bottom, portTo: ln.sbx.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'v' }));
  body.push(arrowHead(ln.sbx.top[0], ln.sbx.top[1], 0, 1));
  body.push(cap(549, 140, 'code', { size: 8.5 }));
  const scorePath = 'M541 112 V140 H326 V164';
  body.push(`<path class="dia-edge" d="${scorePath}"/>`);
  body.push(arrowHead(326, 164, 0, 1));
  body.push(easePulse(scorePath, 0.9, 2.0));
  body.push(cap(430, 134, 'score（规则/RM 路径）', { size: 8.5, anchor: 'middle' }));
  body.push(edge(ln.sbx, ln.trn, { nodes, portFrom: ln.sbx.left, portTo: ln.trn.right, pulse: true, dur: 0.9, delay: 1.2, uid: UID, eid: 'h' }));
  body.push(arrowHead(ln.trn.right[0], ln.trn.right[1], -1, 0));
  body.push(cap(436, 186, '结果', { size: 8.5, anchor: 'middle' }));
  body.push(edge(ln.trn, ln.ws, { nodes, portFrom: ln.trn.left, portTo: ln.ws.right, pulse: true, dur: 1.0, delay: 1.5, uid: UID, eid: 'w' }));
  body.push(arrowHead(ln.ws.right[0], ln.ws.right[1], -1, 0));
  body.push(cap(216, 186, '新权重', { size: 8.5, anchor: 'middle' }));
  body.push(edge(ln.ws, ln.roll, { nodes, portFrom: ln.ws.top, portTo: ln.roll.bottom, pulse: true, dur: 0.9, delay: 1.8, uid: UID, eid: 'u' }));
  body.push(arrowHead(ln.roll.bottom[0], ln.roll.bottom[1], 0, -1));
  body.push(cap(119, 140, 'weight sync', { size: 8.5 }));

  body.push(zone({ x: 36, y: 246, w: 316, h: 98, label: '闭环吞吐 = 三级 min（4.4 §6）' }));
  body.push(cap(52, 280, 'r_roll = Θ/T_out = 48.83 traj/s（教学设定）', { mono: true, size: 8.5 }));
  body.push(cap(52, 298, 'r_sbx = n_sbx/t_exec（9.3 式 (1)）', { mono: true, size: 8.5 }));
  body.push(cap(52, 316, '沙箱池太小 → reward 成瓶颈（9.3 命题 1）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 334, 'n_sbx < λ_code·t_exec = 6.1 拖停 rollout', { size: 8.5 }));
  body.push(zone({ x: 368, y: 246, w: 316, h: 98, label: '这条闭环接起前九 Part 多个组件' }));
  body.push(cap(384, 280, 'KubeRay（4.1）承载 Ray 集群 · Kueue（2.2）配额准入', { size: 8.5 }));
  body.push(cap(384, 298, '沙箱（9.x）跑不可信代码 · weight sync（4.3）同步权重', { size: 8.5 }));
  body.push(cap(384, 316, '观测（8.1）监控各级速率', { size: 8.5 }));
  body.push(cap(384, 334, '10.2 把这条闭环落成端到端 RL 集群参考架构', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 366, 'verl AgentLoop wake/sleep 编排接口：generate_sequences 前 wake_up 全部 async LLM server（触发推理↔训练权重同步），再 sleep（释 KV + 权重 offload）', { size: 9 }));
  body.push(cap(36, 384, 'reward 三路径（4.4）：RM GPU scoring / 规则 CPU / 沙箱 CPU —— code reward 经 SandboxFusion（9.3），RLVR 全过=1；流式条件：rule/RM 有独立资源池', { size: 9 }));
  return scene(720, 400, body, { label: 'RL 联动闭环：rollout 引擎池生成轨迹到 replay buffer TransferQueue tag value 采就绪 batch 到 reward 服务 RM GPU 规则 CPU 沙箱 CPU，code 路径到 SandboxFusion 沙箱远程 CPU 池结果回 trainer，score 规则 RM 路径直回 trainer 训练池消费就绪 batch，新权重到 weight sync 广播 wake sleep 触发回 rollout；闭环吞吐等于 min r_roll r_rew r_train，r_roll 48.83 traj/s r_sbx 等于 n_sbx 除 t_exec，沙箱池太小 reward 成瓶颈 n_sbx 小于 6.1 拖停 rollout；KubeRay 承载 Kueue 配额沙箱跑不可信代码观测监控速率，10.2 落成端到端 RL 参考架构；AgentLoop wake_up 触发权重同步 sleep 释 KV offload' }).svg();
}

/* ============================================================
 * 10.1 §5.2（block 4）— 组件依赖图 + 命题 2 控制面/数据面解耦
 * ============================================================ */
function dependencyGraph() {
  const UID = 'c10e';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['etcd', '#f3f1ea', '#e7e3d8'], ['ap', '#ecf0f6', '#dfe6ef'], ['sch', '#f8ebe6', '#f1d8cf'], ['kl', '#ecf2ec', '#dfe9df'], ['rt', '#f0f0f4', '#e4e4ec']]));
  body.push(cap(36, 26, '组件依赖图（A→B 表 B 依赖 A）：控制面故障不杀已运行数据面（命题 2），但阻断故障恢复闭环', { size: 11.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['etcd', 36, 90, 'etcd', 'desired state', 'etcd', '#c6c0af'],
    ['ap', 156, 110, 'apiserver', '唯一入口', 'ap', '#aebcd2'],
    ['sch', 296, 110, 'scheduler', '新绑定', 'sch', '#cf9d92'],
    ['kl', 436, 100, 'kubelet', '本地缓存', 'kl', '#a9bfa9'],
    ['rt', 566, 118, 'container runtime', '→ 数据面负载', 'rt', '#b6b6c4'],
  ];
  chain.forEach(([id, x, w, title, sub, g, stroke], i) => {
    body.push(titleCard(UID, g, x, 56, w, 48, stroke, title, sub, 9.5, 8));
    const n = { id, x, y: 56, w, h: 48, right: [x + w, 80], left: [x, 80], top: [x + w / 2, 56], bottom: [x + w / 2, 104] };
    nodes.push(n);
    if (i > 0) {
      const prev = nodes[i - 1];
      body.push(edge(prev, n, { nodes, portFrom: prev.right, portTo: n.left, pulse: true, dur: 0.9, delay: i * 0.3, uid: UID, eid: `c${i}` }));
      body.push(arrowHead(n.left[0], n.left[1], 1, 0));
    }
  });
  const branches = [
    ['cm', 156, 180, 'controller-manager/operators', 'JobSet/KubeRay/NVSentinel', 'ap', '#aebcd2', 8],
    ['dp', 366, 140, 'device plugin', 'allocatable 通告', 'etcd', '#c6c0af', 9.5],
    ['dcgm', 536, 148, 'DCGM exporter', '→Prometheus→NVSentinel', 'kl', '#a9bfa9', 9],
  ];
  branches.forEach(([id, x, w, title, sub, g, stroke, ts], i) => {
    body.push(titleCard(UID, g, x, 156, w, 48, stroke, title, sub, ts, 8));
    const n = { id, x, y: 156, w, h: 48, right: [x + w, 180], left: [x, 180], top: [x + w / 2, 156], bottom: [x + w / 2, 204] };
    nodes.push(n);
    body.push(edge(nodes[1], n, { nodes, portFrom: nodes[1].bottom, portTo: n.top, pulse: true, dur: 1.0, delay: 1.6 + i * 0.25, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(n.top[0], n.top[1], 0, 1));
  });

  body.push(zone({ x: 36, y: 228, w: 316, h: 98, label: 'kubelet 本地 PodSpec 缓存（命题 2 关键）' }));
  body.push(cap(52, 262, 'kubelet 本地缓存 PodSpec，独立经 CRI 维持', { size: 8.5 }));
  body.push(cap(52, 280, '已运行容器，不依赖控制面在线', { size: 8.5 }));
  body.push(cap(52, 298, '控制面故障切断「决策→指令」通路（新 bind/reconcile）', { size: 8.5 }));
  body.push(cap(52, 316, '不是「已运行容器」的执行通路', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 228, w: 316, h: 98, label: '故障传播（影响域 = 未完成操作）' }));
  body.push(cap(384, 262, 'device plugin 挂 → allocatable 降，新 GPU 调度 Pending', { size: 8 }));
  body.push(cap(384, 280, 'scheduler 挂 → 新 Pod 不绑定，扩容/重调度停', { size: 8 }));
  body.push(cap(384, 298, 'etcd/apiserver 挂 → 全部 reconcile/新调度停', { size: 8 }));
  body.push(cap(384, 316, '三者已运行数据面均不受影响（kubelet 缓存）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 348, '深层传播：控制面故障阻断故障恢复闭环 —— R_replace 依赖 scheduler 绑定备机、R_isolate 依赖 NVSentinel 写 node condition，etcd 不可用时这些环全停', { size: 9 }));
  body.push(cap(36, 366, '「控制面故障不影响已运行负载」≠「无代价」：代价是恢复能力丧失，正在跑的负载一旦再故障就无法自愈 —— 控制面可用性是恢复闭环的前提', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 384, '沙箱运行时故障：workload 在隔离边界内终止，不扩散 host（9.x）；DCGM/exporter 故障 → 观测盲区，NVSentinel 检测环失效（probe watchdog 兜底）', { size: 9 }));
  return scene(720, 400, body, { label: '组件依赖图箭头表依赖方向：etcd 到 apiserver 到 scheduler 到 kubelet 到 container runtime 到数据面负载主链；apiserver 分支 controller-manager 各 operator JobSet KubeRay NVSentinel、device plugin allocatable 通告、DCGM exporter Prometheus NVSentinel 治理；命题 2 控制面数据面解耦 kubelet 本地缓存 PodSpec 独立经 CRI 维持已运行容器不依赖控制面在线，控制面故障切断决策到指令通路新 bind reconcile 不是已运行容器执行通路；故障传播 device plugin 挂 allocatable 降新 GPU 调度 Pending，scheduler 挂新 Pod 不绑定，etcd apiserver 挂全部 reconcile 停，已运行数据面均不受影响；深层传播控制面故障阻断恢复闭环 R_replace R_isolate 停，恢复能力丧失是代价，控制面可用性是恢复闭环前提；沙箱运行时故障边界内终止不扩散 host' }).svg();
}

/* ============================================================
 * 10.1 §5.1（afterHeading）— 控制面串联吞吐瓶颈（命题 1，min(290,70)=70→29.3s）
 * ============================================================ */
function serialBottleneck() {
  const UID = 'c10f';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['js', '#ecf0f6', '#dfe6ef'], ['sch', '#f8ebe6', '#f1d8cf'], ['nd', '#f3f1ea', '#e7e3d8'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));
  body.push(cap(36, 26, '控制面串联吞吐瓶颈（命题 1）：r_loop = min_i r_i —— 创建侧（JobSet 290/s）≠ 绑定侧（scheduler ~70/s）', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(titleCard(UID, 'js', 36, 56, 180, 56, '#aebcd2', 'JobSet controller', '创建侧 290 pods/s（@15k 节点）', 10.5, 8.5));
  body.push(titleCard(UID, 'sch', 306, 56, 180, 56, '#cf9d92', 'kube-scheduler', '绑定侧 qps 50 → ~70 pods/s', 10.5, 8.5));
  body.push(titleCard(UID, 'nd', 556, 56, 128, 56, '#c6c0af', 'node 绑定', '2048 Pod 重调度', 10.5, 8.5));
  const js = { id: 'js', x: 36, y: 56, w: 180, h: 56, right: [216, 84], left: [36, 84], top: [126, 56], bottom: [126, 112] };
  const sch = { id: 'sch', x: 306, y: 56, w: 180, h: 56, right: [486, 84], left: [306, 84], top: [396, 56], bottom: [396, 112] };
  const nd = { id: 'nd', x: 556, y: 56, w: 128, h: 56, right: [684, 84], left: [556, 84], top: [620, 56], bottom: [620, 112] };
  nodes.push(js, sch, nd);
  body.push(edge(js, sch, { nodes, portFrom: js.right, portTo: sch.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(sch.left[0], sch.left[1], 1, 0));
  body.push(cap(261, 74, '串联 min', { size: 8.5, anchor: 'middle' }));
  body.push(edge(sch, nd, { nodes, portFrom: sch.right, portTo: nd.left, pulse: true, dur: 1.0, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(nd.left[0], nd.left[1], 1, 0));

  body.push(cap(36, 132, '两侧吞吐对比（条宽 ∝ pods/s，1.6 px/(pods/s)）：', { size: 9.5 }));
  body.push(cap(150, 151, '创建 290', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="140" width="464" height="14" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(632, 151, '290/s', { mono: true, size: 9 }));
  body.push(cap(150, 175, '绑定 70', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="164" width="112" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(280, 175, '70/s = min', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 204, 'r_loop = min(290, 70) = 70 pods/s；T ≥ 2048/70 = 29.3s（式 1）', { mono: true, size: 10, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 220, w: 648, h: 92, label: 'R 六环（3.4 式 (2)，数据面恢复时间；条宽 ∝ 秒，2 px/s）' }));
  const segs = [[30, '#181b20', 'detect', '15s'], [60, '#c4503f', 'locate', '30s'], [120, '#c9c4b8', 'isolate', '60s'], [240, '#cbb98d', 'replace', '120s'], [20, '#181b20', 'reload', '10s'], [120, '#c4503f', 'rebuild', '60s']];
  let sx = 52;
  segs.forEach(([w, fill, lab, val], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(0.4 + i * 0.15).toFixed(2)}" x="${sx}" y="252" width="${w}" height="16" rx="3" fill="${fill}" opacity="${fill === '#c4503f' ? 0.8 : 1}"/>`);
    body.push(cap(sx + w / 2, 280, lab, { mono: true, size: 8, anchor: 'middle' }));
    body.push(cap(sx + w / 2, 292, val, { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
    sx += w;
  });
  body.push(cap(52, 306, 'R = 295s ≈ 4.9min；R/MTBF = 2.95%、2R/T* ≈ 7.6（R 主导故障损失）', { size: 8.5 }));

  body.push(zone({ x: 36, y: 326, w: 316, h: 98, label: '三个数不矛盾（不同环 / 不同侧）' }));
  body.push(cap(52, 360, '7s = JobSet 创建侧下界（2048/290，3.4）', { size: 8.5 }));
  body.push(cap(52, 378, '29.3s = 绑定环下界（2048/70，本章新算）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 396, 'R_replace=120s 教学值已含备机调度+容器启动', { size: 8.5 }));
  body.push(cap(52, 414, 'agent-sandbox sustained 70-85/s/pool 同受此 qps 限（9.2）', { size: 8 }));
  body.push(zone({ x: 368, y: 326, w: 316, h: 98, label: '命题 1 证明路线' }));
  body.push(cap(384, 360, '稳态下相邻组件间队列长度有界', { size: 8.5 }));
  body.push(cap(384, 378, '→ 进入率 = 离开率逐级相等', { size: 8.5 }));
  body.push(cap(384, 396, '→ 整链速率 = 最慢级 min_i r_i', { size: 8.5 }));
  body.push(cap(384, 414, '与 4.4 §6 数据管线 min 结构相同、对象不同（控制面链）', { size: 8 }));

  body.push(sealBox(36, 436, 648, 26));
  body.push(cap(48, 453, '坑：把 JobSet 创建吞吐当重调度速率 —— 创建 Pod 写进 etcd 是创建侧（290/s），绑定 Pod 到 node 是绑定侧（qps 50 → ~70/s），串联取 min', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 478, '并行化（多 pool 分片，9.2）提升该级 r_i，瓶颈移到下一最慢级 —— 分片是绑定侧闸的平台侧对策', { size: 9 }));
  return scene(720, 492, body, { label: '控制面串联吞吐瓶颈命题 1：n_comp 个组件串联稳态闭环处理率 r_loop 等于 min_i r_i，重调度 n_pod 个 Pod 时间下界 n_pod 除 min r_i；JobSet controller 创建侧 290 pods/s 每 15k 节点，kube-scheduler 绑定侧 qps 50 约 70 pods/s，串联 min 290 70 等于 70，2048 除 70 等于 29.3s；两侧吞吐比例条 290 对 70；R 六环 15 30 60 120 10 60 合 295s 约 4.9min R 除 MTBF 2.95%；三个数不矛盾 7s 创建侧下界 29.3s 绑定环下界 R_replace 120s 教学值已含备机调度容器启动，agent-sandbox sustained 70 到 85 同 qps 限；证明稳态队列有界进入率等于离开率整链最慢级定速率，与 4.4 数据管线 min 结构相同对象不同；分片提升该级 r_i 瓶颈移下一最慢级' }).svg();
}

/* ============================================================
 * 10.1 §6（afterHeading）— 最终一致收敛（T_wire 式 2）+ 中间态合法
 * ============================================================ */
function eventualConsistency() {
  const UID = 'c10g';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));
  body.push(cap(36, 26, '控制面最终一致：T_wire = Σ(L/2 + p_rec/2 + a)；中间态是合法相位，watch lag 非零；「最终」以控制面在线为前提', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 132, label: '收敛时间计算（教学构造，hop 值标注）：信号到达均匀分布 → 期望等待半周期' }));
  body.push(cap(52, 78, 'hop', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(300, 78, 'L', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(350, 78, 'p_rec', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(410, 78, 'a', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(460, 78, 'E[hop] = L/2 + p_rec/2 + a', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  const hops = [
    ['node condition→NVSentinel quarantine', '0.5', '1.0', '1.0', '1.75'],
    ['quarantine→drain 决策', '0.5', '1.0', '2.0', '2.75'],
    ['drain→JobSet restart', '1.0', '2.0', '5.0', '6.50'],
  ];
  hops.forEach(([name, l, p, a, e], i) => {
    const y = 100 + i * 22;
    if (i === 2) body.push(`<rect x="48" y="${y - 12}" width="620" height="18" rx="4" fill="url(#${UID}-panel)"/>`);
    body.push(cap(52, y, name, { size: 8.5 }));
    body.push(cap(300, y, l, { mono: true, size: 8.5 }));
    body.push(cap(350, y, p, { mono: true, size: 8.5 }));
    body.push(cap(410, y, a, { mono: true, size: 8.5 }));
    body.push(cap(460, y, e, { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 166, 'T_wire 期望 = 1.75 + 2.75 + 6.50 = 11.0s（上界 Σ(L+p_rec+a) = 14.0s）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 190, w: 316, h: 104, label: '中间态合法（不是 bug）' }));
  body.push(cap(52, 224, 'Pod：Pending→ContainerCreating→Running', { mono: true, size: 8.5 }));
  body.push(cap(52, 242, 'scheduler 已 bind 但 kubelet 还没起容器：', { size: 8.5 }));
  body.push(cap(52, 260, '「desired 已调度、actual 未运行」是合法中间态', { size: 8.5 }));
  body.push(cap(52, 278, '判失败看 reconcile 是否持续收敛，非瞬时状态', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 190, w: 316, h: 104, label: '收敛条件 + watch lag' }));
  body.push(cap(384, 224, 'reconcile 持续 + watch 不丢事件（informer relist 兜底）', { size: 8 }));
  body.push(cap(384, 242, '→ actual 终收敛到 desired；controller 故障/事件永久丢失', { size: 8 }));
  body.push(cap(384, 260, '→ 停在中间态（「最终」以控制面在线为前提）', { size: 8 }));
  body.push(cap(384, 278, 'watch lag 非零：~10KB/对象，高密度 batch spike MVCC/watch ring', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 316, '注意：T_wire 是控制面状态收敛的跨组件传播附加，R=295s 是数据面恢复时间 —— 两视角部分重叠（R_isolate 的 cordon 决策含 watch），不可简单相加得总时延', { size: 9 }));
  body.push(cap(36, 334, '联动闭环总时延 T_loop 须按关键路径取重叠环的并集；本章给两视角各自的计算，精确合并留作练习 4 讨论', { size: 9 }));
  body.push(sealBox(36, 346, 648, 26));
  body.push(cap(48, 363, '坑：把控制面中间态当 bug、把 watch lag 当零 → 误报故障/低估闭环时延；informer 周期性 relist 兜底丢事件，收敛时间随规模涨（9.2）', { size: 9.5, color: 'var(--seal-deep)' }));
  return scene(720, 386, body, { label: '控制面最终一致收敛式 2 T_wire 等于每 hop L 除 2 加 p_rec 除 2 加 a 求和，信号到达均匀分布期望等待半周期；三 hop 教学值 node condition 到 NVSentinel quarantine 0.5 1.0 1.0 期望 1.75，quarantine 到 drain 决策 0.5 1.0 2.0 期望 2.75，drain 到 JobSet restart 1.0 2.0 5.0 期望 6.50，T_wire 期望 11.0s 上界 14.0s；中间态合法 Pod Pending ContainerCreating Running，scheduler 已 bind kubelet 未起容器是合法相位，判失败看 reconcile 持续收敛非瞬时状态；收敛条件 reconcile 持续 watch 不丢事件 informer relist 兜底，controller 故障停中间态，最终以控制面在线为前提；watch lag 非零每对象 10KB 高密度 spike MVCC watch ring；T_wire 与 R 295s 两视角部分重叠不可简单相加，T_loop 按关键路径取并集' }).svg();
}

/* ============================================================
 * 10.1 §4.2（afterHeading）— 弹性闭环：KEDA 0↔1 / HPA 1↔N + 整组重建
 * ============================================================ */
function elasticLoop() {
  const UID = 'c10q';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['m', '#f8ebe6', '#f1d8cf'], ['p', '#f5efe2', '#ece4d0'], ['k', '#ecf0f6', '#dfe6ef'], ['h', '#ecf2ec', '#dfe9df'], ['r', '#f3f1ea', '#e7e3d8'], ['rz', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 26, '弹性闭环：引擎 metrics → Prometheus → KEDA（0↔1）→ HPA（1↔N）→ 副本变更 → 训练侧整组重建', { size: 11.5, color: 'var(--ink-soft)' }));

  const chain = [
    ['m', 36, 120, '引擎 metrics', 'inflight / queue', 'm', '#cf9d92'],
    ['p', 186, 120, 'Prometheus', 'scrape + alert', 'p', '#cbb98d'],
    ['k', 336, 120, 'KEDA ScaledObject', '0↔1 activation', 'k', '#aebcd2'],
    ['h', 486, 90, 'HPA', '1↔N', 'h', '#a9bfa9'],
    ['r', 606, 78, '副本变更', '新 Pod 调度', 'r', '#c6c0af'],
  ];
  const cn = {};
  chain.forEach(([id, x, w, title, sub, g, stroke]) => {
    body.push(titleCard(UID, g, x, 56, w, 60, stroke, title, sub, 9.5, 8));
    cn[id] = { id, x, y: 56, w, h: 60, right: [x + w, 86], left: [x, 86], top: [x + w / 2, 56], bottom: [x + w / 2, 116] };
    nodes.push(cn[id]);
  });
  [[cn.m, cn.p, 0], [cn.p, cn.k, 0.3], [cn.k, cn.h, 0.6], [cn.h, cn.r, 0.9]].forEach(([a, b, dl], i) => {
    body.push(edge(a, b, { nodes, portFrom: a.right, portTo: b.left, pulse: true, dur: 1.0, delay: dl, uid: UID, eid: `e${i}` }));
    body.push(arrowHead(b.left[0], b.left[1], 1, 0));
  });
  body.push(titleCard(UID, 'rz', 36, 150, 200, 56, '#cf9d92', 'rendezvous 重建', '全 worker 停止 · 新 WorkerGroup', 10.5, 8.5));
  const rzPath = 'M645 116 V134 H136 V150';
  body.push(`<path class="dia-edge strong" d="${rzPath}"/>`);
  body.push(arrowHead(136, 150, 0, 1));
  body.push(easePulse(rzPath, 1.2, 2.0));
  body.push(cap(250, 172, 'membership change：scale up/down 都全停重启', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(250, 190, '新 RANK/WORLD_SIZE —— 不是加一个 Pod 就完事', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 224, w: 316, h: 96, label: '两个周期 = 决策环时延来源（§5）' }));
  body.push(cap(52, 258, 'KEDA pollingInterval 30 s', { mono: true, size: 9 }));
  body.push(cap(52, 276, 'cooldownPeriod 300 s（仅 scale-to-0）', { mono: true, size: 9 }));
  body.push(cap(52, 294, 'CPU/memory trigger 不支持 scale-to-zero', { size: 8.5 }));
  body.push(cap(52, 312, '（源码 always-active）', { size: 8.5 }));
  body.push(zone({ x: 368, y: 224, w: 316, h: 96, label: '分工与防抖' }));
  body.push(cap(384, 258, 'KEDA 管 0↔1（scaler IsActive）', { size: 8.5 }));
  body.push(cap(384, 276, 'HPA 管 1↔N（KEDA 生成并拥有 HPA）', { size: 8.5 }));
  body.push(cap(384, 294, 'Prometheus scaler 直查，无需 adapter', { size: 8.5 }));
  body.push(cap(384, 312, 'stabilizationWindow / cooldown 防频繁伸缩', { size: 8.5 }));

  body.push(sealBox(36, 332, 648, 26));
  body.push(cap(48, 349, '坑：把弹性当平滑扩容 —— 训练侧每次 membership change 都是一次全停重启，重建成本须算进闭环时延，频繁伸缩会被重建开销吃掉收益', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 374, '编排含义：弹性决策须把 rendezvous 重建成本算进闭环时延（5.2 的 stabilizationWindow / cooldown 正是为此）', { size: 9 }));
  return scene(720, 390, body, { label: '弹性闭环：引擎 metrics inflight queue 到 Prometheus scrape alert 到 KEDA ScaledObject 0 到 1 activation 到 HPA 1 到 N 到副本变更新 Pod 调度，再经 membership change 到 rendezvous 重建全 worker 停止新 WorkerGroup 新 RANK WORLD_SIZE；KEDA pollingInterval 30s cooldownPeriod 300s 仅 scale-to-0 是决策环时延来源，CPU memory trigger 不支持 scale-to-zero；KEDA 管 0 到 1 HPA 管 1 到 N，Prometheus scaler 直查无需 adapter，stabilizationWindow cooldown 防频繁伸缩；弹性不是平滑扩容，重建成本须算进闭环时延' }).svg();
}

/* ============================================================
 * 10.2 §1（afterHeading）— 三套参考架构几何：分池比例条
 * ============================================================ */
function threeArch() {
  const UID = 'c10r';
  const body = [];
  body.push(gradDefs(UID, [['t', '#f7edde', '#f0e1c8'], ['r', '#ecf0f6', '#dfe6ef'], ['s', '#eef1f4', '#e2e7ec'], ['warm', '#cbb98d', '#b3a077'], ['cool', '#aebcd2', '#9fb0c6'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0']]));
  body.push(cap(36, 26, '三套参考架构几何：同一 HGX H100 8-GPU 节点、K8S v1.37；GPU 按 workload 分池，spare/headroom 单列', { size: 11.5, color: 'var(--ink-soft)' }));

  const rows = [
    ['t', 56, '#cbb98d', '训练 T · 18 节点', '70B dense，2 个 64-GPU gang 作业', [[320, 'warm', 'train 128'], [20, 'seal', ''], [20, 'soft', '']], 'train 128 + spare 8 + headroom 8 = 144', '144 GPU'],
    ['r', 132, '#aebcd2', 'RL R · 16 节点', 'verl separate_async，RLVR 代码 reward', [[160, 'warm', 'rollout 64'], [120, 'cool', 'train 48'], [40, 'seal', '']], 'rollout 64 + train 48 + spare 16 = 128', '128 GPU'],
    ['s', 208, '#9fb0c6', 'serving S · 24 节点', '两租户 PD 分离（照 8.3 设定）', [[440, 'cool', 'online 176'], [40, 'seal', '']], 'online 176 + spare 16 = 192', '192 GPU'],
  ];
  rows.forEach(([g, y, stroke, name, wl, segs, legend, total], ri) => {
    body.push(gradCard(UID, g, 36, y, 648, 64, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 26}" font-size="13">${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 48}" font-size="8.5">${wl}</text>`);
    let bx = 200;
    segs.forEach(([w, fill, lab], i) => {
      body.push(`<rect class="sig-bar" style="--i:${(ri * 0.3 + i * 0.15).toFixed(2)}" x="${bx}" y="${y + 12}" width="${w}" height="24" rx="4" fill="url(#${UID}-${fill})"/>`);
      if (lab) body.push(cap(bx + w / 2, y + 28, lab, { mono: true, size: 8.5, anchor: 'middle', color: fill === 'seal' ? 'var(--paper-raised)' : 'var(--ink)' }));
      bx += w;
    });
    body.push(cap(300, y + 48, legend, { mono: true, size: 8.5 }));
    body.push(cap(668, y + 48, total, { mono: true, size: 11, anchor: 'end', weight: '650', color: 'var(--ink-soft)' }));
  });

  body.push(cap(36, 296, '单位成本照 8.3：c_TCO=13564.5 USD/年/GPU、u_eff=1.5485 USD/GPU-hour；CPU 节点 c_cpu=4000 USD/年（教学假设）', { size: 9 }));
  body.push(cap(36, 314, '条宽 ∝ GPU 数（2.5 px/GPU）；spare 与 headroom 单列、不与 workload 池相交（§5 命题 1）', { size: 9 }));
  body.push(cap(36, 332, '平台版本 pin tag：Volcano v1.16.1 / Kueue v0.20.8 / Trainer v2.4.0 / JobSet v0.13.1 / KubeRay v1.8.0 / Ray 2.60.1 / verl v0.9.1', { size: 8.5 }));
  body.push(cap(36, 348, 'KServe v0.21.0 / llm-d v1.0.0 / GIE v1.6.2 / KEDA v2.21.1 / NVSentinel v1.33.0 / GPU Operator v26.7.3 / agent-sandbox v1.0.12', { size: 8.5 }));
  return scene(720, 364, body, { label: '三套参考架构几何比例条：训练 T 18 节点 144 GPU 分池 train 128 spare 8 headroom 8，70B dense 两个 64-GPU gang 作业；RL R 16 节点 128 GPU 分池 rollout 64 train 48 spare 16，verl separate_async RLVR 代码 reward；serving S 24 节点 192 GPU 分池 online 176 spare 16，两租户 PD 分离；条宽正比 GPU 数 2.5 px 每卡，spare headroom 单列不相交；单位成本 c_TCO 13564.5 u_eff 1.5485 c_cpu 4000 教学；平台版本 pin tag 全列' }).svg();
}

/* ============================================================
 * 10.2 §2（afterHeading）— 训练集群 T 参考架构（18 节点/144 GPU）
 * ============================================================ */
function trainCluster() {
  const UID = 'c10h';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['tj', '#f8ebe6', '#f1d8cf'], ['js', '#ecf0f6', '#dfe6ef'], ['ck', '#f5efe2', '#ece4d0'], ['ink', '#181b20', '#3a3f47'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']]));
  body.push(cap(36, 26, '训练集群 T（18 节点 / 144 GPU）：控制面四件套「准入 + 编排 + 容错 + 观测」；分池 128+8+8=144（命题 1 守恒）', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 280, h: 200, label: '控制面（CPU 节点 ×2）' }));
  body.push(cap(52, 78, 'Kueue ClusterQueue', { mono: true, size: 9 }));
  body.push(cap(52, 94, 'q_quota=128（train）配额准入（2.2）', { size: 8.5 }));
  body.push(cap(52, 114, 'Volcano gang scheduler', { mono: true, size: 9 }));
  body.push(cap(52, 130, 'Pod 级 gang 放置 + 拓扑（2.3）', { size: 8.5 }));
  body.push(cap(52, 150, 'Trainer v2 → JobSet controller', { mono: true, size: 9 }));
  body.push(cap(52, 166, 'TrainJob 调谐成 JobSet+LWS · failurePolicy（3.1）', { size: 8 }));
  body.push(cap(52, 186, 'NVSentinel + Prometheus/DCGM', { mono: true, size: 9 }));
  body.push(cap(52, 202, '故障编排 + 观测（3.4/8.1）', { size: 8.5 }));
  body.push(cap(52, 224, '每节点 DaemonSet 0.4 CPU（§5，边际成本 0）', { size: 8.5 }));

  body.push(zone({ x: 340, y: 44, w: 344, h: 200, label: '数据面（GPU 节点 ×16 + spare/headroom）' }));
  body.push(titleCard(UID, 'tj', 356, 76, 190, 44, '#cf9d92', 'TrainJob（70B, n=64）×2', 'numNodes 8 × 8 GPU = 64 gang', 9.5, 8));
  body.push(titleCard(UID, 'js', 356, 140, 190, 40, '#aebcd2', 'JobSet → 64 Pod/作业', 'device plugin 分 GPU（1.1）', 9.5, 8));
  body.push(titleCard(UID, 'ck', 356, 196, 190, 36, '#cbb98d', 'checkpoint 异步 staging', 'GPU→pinned host→并行 FS（3.3）', 9, 8));
  const tj = { id: 'tj', x: 356, y: 76, w: 190, h: 44, right: [546, 98], left: [356, 98], top: [451, 76], bottom: [451, 120] };
  const js = { id: 'js', x: 356, y: 140, w: 190, h: 40, right: [546, 160], left: [356, 160], top: [451, 140], bottom: [451, 180] };
  const ck = { id: 'ck', x: 356, y: 196, w: 190, h: 36, right: [546, 214], left: [356, 214], top: [451, 196], bottom: [451, 232] };
  nodes.push(tj, js, ck);
  body.push(edge(tj, js, { nodes, portFrom: tj.bottom, portTo: js.top, pulse: true, dur: 0.9, delay: 0.3, uid: UID, eid: 'a' }));
  body.push(arrowHead(js.top[0], js.top[1], 0, 1));
  body.push(edge(js, ck, { nodes, portFrom: js.bottom, portTo: ck.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'b' }));
  body.push(arrowHead(ck.top[0], ck.top[1], 0, 1));
  body.push(edge([316, 98], [356, 98], { pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'g' }));
  body.push(arrowHead(356, 98, 1, 0));
  body.push(cap(336, 90, '准入', { size: 8, anchor: 'middle' }));
  body.push(cap(560, 90, '2 个 64-GPU gang 作业', { size: 8.5 }));
  body.push(cap(560, 156, '整节点交付（8 卡/节点）', { size: 8.5 }));
  body.push(cap(560, 212, 'δ₀≪δ₁（3.3 已讲）', { size: 8.5 }));

  body.push(cap(36, 262, 'GPU 分池守恒（式 1）：train 128 + spare 8 + headroom 8 = 144；gang 量子化 8⌈n/8⌉（n=60 → 实占 64，损失 4；n=64 损失 0）', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="270" width="461" height="18" rx="3" fill="url(#${UID}-ink)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="497" y="270" width="29" height="18" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.35" x="526" y="270" width="29" height="18" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(36, 304, 'train 128（2×64 gang）；条宽 ∝ GPU 数（3.2 px/GPU）', { size: 8.5 }));
  body.push(cap(562, 284, 'spare 8 / headroom 8', { size: 8 }));

  body.push(zone({ x: 36, y: 318, w: 316, h: 88, label: '部署路径延迟（另一组预算）' }));
  body.push(cap(52, 352, 'TrainJob 提交→开训 = Kueue 准入 + gang 放置', { size: 8.5 }));
  body.push(cap(52, 370, '+ 镜像拉取 + checkpoint 加载（秒–分钟级）', { size: 8.5 }));
  body.push(cap(52, 388, '故障恢复 R≈295s 决定 spare/headroom（8.2）', { size: 8.5 }));
  body.push(cap(52, 402, '不是请求路径，不进 TTFT（§6）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 318, w: 316, h: 88, label: '选型判断句 + 坑' }));
  body.push(cap(384, 352, '四件套各管一段，不是把四个调度器叠起来', { size: 8.5 }));
  body.push(cap(384, 370, 'Kueue 配额 vs Volcano 放置 = 2.2/2.1 两层', { size: 8.5 }));
  body.push(cap(384, 388, 'kube-scheduler 逐 Pod → 64-GPU gang 部分分配互等死锁', { size: 8 }));
  body.push(cap(384, 402, 'NVSentinel 默认只监控：quarantine/drain 渐进开启', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 428, 'helm 依赖拓扑序（1.4 命题 2）：gpu-operator（dcgm.enabled=true）→ kueue 0.20.8 → volcano 1.16.1 → trainer 2.4.0；TrainJob 经 queue-name label 准入（教学配置）', { size: 8.5 }));
  return scene(720, 446, body, { label: '训练集群 T 参考架构 18 节点 144 GPU：控制面 CPU 节点 2 个 Kueue ClusterQueue q_quota 128 配额准入 Volcano gang scheduler Pod 级 gang 放置拓扑 Trainer v2 调谐 TrainJob 成 JobSet LWS failurePolicy NVSentinel Prometheus DCGM 故障编排观测，每节点 DaemonSet 0.4 CPU 边际成本 0；数据面 TrainJob 70B n64 两个 numNodes 8 乘 8 GPU 64 gang 到 JobSet 64 Pod 每作业 device plugin 分 GPU 到 checkpoint 异步 staging GPU pinned host 并行文件系统；分池守恒 train 128 spare 8 headroom 8 等于 144，gang 量子化 8 上取整 n 除 8，n60 实占 64 损失 4 n64 损失 0；部署路径延迟 Kueue 准入 gang 放置镜像拉取 checkpoint 加载秒分钟级，R 295s 决定 spare headroom，不进 TTFT；四件套各管一段非叠调度器，kube-scheduler 逐 Pod gang 死锁，NVSentinel 渐进开启；helm 拓扑序 gpu-operator kueue volcano trainer' }).svg();
}

/* ============================================================
 * 10.2 §3（afterHeading）— RL 集群 R 参考架构（128 GPU + CPU 沙箱池）
 * ============================================================ */
function rlCluster() {
  const UID = 'c10i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['rc', '#ecf0f6', '#dfe6ef'], ['tp', '#f8ebe6', '#f1d8cf'], ['sf', '#f5efe2', '#ece4d0'], ['wp', '#ecf2ec', '#dfe9df']]));
  body.push(cap(36, 26, 'RL 集群 R（16 GPU 节点 / 128 GPU + CPU 沙箱池 ×4）：GPU 池 + CPU 沙箱池分开配置；两层 gang（Kueue + Ray PG）', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 200, h: 180, label: '控制面（CPU ×2）' }));
  ['Kueue（两层 gang）', 'KubeRay operator', 'verl driver', 'reward router', 'Prometheus'].forEach((t, i) => {
    body.push(cap(52, 78 + i * 20, t, { mono: true, size: 9 }));
  });
  body.push(cap(52, 184, '准入整 RayCluster 资源', { size: 8.5 }));
  body.push(cap(52, 200, '→ Ray PG 原子预留 bundle', { size: 8.5 }));

  body.push(zone({ x: 252, y: 44, w: 220, h: 180, label: 'GPU 数据面（128 GPU）' }));
  body.push(titleCard(UID, 'rc', 268, 76, 188, 44, '#aebcd2', 'RayCluster · rollout 池', '64 GPU（8 节点 ×8）', 9.5, 8));
  body.push(titleCard(UID, 'tp', 268, 136, 188, 44, '#cf9d92', 'train 池 48 GPU', 'separate_async（4.2）', 9.5, 8));
  const rc = { id: 'rc', x: 268, y: 76, w: 188, h: 44, right: [456, 98], left: [268, 98], top: [362, 76], bottom: [362, 120] };
  const tp = { id: 'tp', x: 268, y: 136, w: 188, h: 44, right: [456, 158], left: [268, 158], top: [362, 136], bottom: [362, 180] };
  nodes.push(rc, tp);
  body.push(cap(268, 206, 'spare 16 · 64+48+16=128（守恒）', { size: 8.5 }));
  body.push(edge([236, 98], [268, 98], { pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'g' }));
  body.push(arrowHead(268, 98, 1, 0));

  body.push(zone({ x: 488, y: 44, w: 196, h: 180, label: 'CPU 沙箱池（×4 节点）' }));
  body.push(titleCard(UID, 'sf', 504, 76, 164, 44, '#cbb98d', 'SandboxFusion', 'agent-sandbox 编排', 9.5, 8));
  body.push(titleCard(UID, 'wp', 504, 136, 164, 44, '#a9bfa9', 'warm pool 预启动', 'n_sbx=6.1 ≪ 256 闸（4.4）', 9.5, 8));
  const sf = { id: 'sf', x: 504, y: 76, w: 164, h: 44, right: [668, 98], left: [504, 98], top: [586, 76], bottom: [586, 120] };
  const wp = { id: 'wp', x: 504, y: 136, w: 164, h: 44, right: [668, 158], left: [504, 158], top: [586, 136], bottom: [586, 180] };
  nodes.push(sf, wp);
  body.push(edge(sf, wp, { nodes, portFrom: sf.bottom, portTo: wp.top, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 's' }));
  body.push(arrowHead(wp.top[0], wp.top[1], 0, 1));
  body.push(cap(504, 206, 'RLVR 代码 reward → 沙箱 CPU', { size: 8 }));
  body.push(edge(tp, sf, { nodes, portFrom: tp.right, portTo: sf.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'r' }));
  body.push(arrowHead(sf.left[0], sf.left[1], 1, 0));
  body.push(cap(452, 130, 'reward 请求', { size: 8, anchor: 'end' }));

  body.push(zone({ x: 36, y: 240, w: 316, h: 98, label: 'weight sync 接线（4.3 已讲）' }));
  body.push(cap(52, 274, 'train 池每步广播新权重给 rollout 池（NCCL group）', { size: 8.5 }));
  body.push(cap(52, 292, '7B bf16：2N_a=14 GB/步，25 GB/s 下界 0.56s', { mono: true, size: 8.5 }));
  body.push(cap(52, 310, 'separate_async：sync 与 rollout 重叠，staleness 预算 8', { size: 8.5 }));
  body.push(cap(52, 328, 'rollout/train 须同 DC —— 跨 DC 带宽骤降撞穿预算', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 240, w: 316, h: 98, label: 'reward 选型 + 沙箱安全边界' }));
  body.push(cap(384, 274, 'RLVR 代码 reward → 沙箱 CPU 池，省 RM GPU（11 卡）', { size: 8.5 }));
  body.push(cap(384, 292, '沙箱池用 CPU 节点：code execution 不吃 GPU（9.3）', { size: 8.5 }));
  body.push(cap(384, 310, 'lite = overlayfs+chroot+cgroup v1+netns+pid ns，无 seccomp', { size: 8 }));
  body.push(cap(384, 328, '多租户不可信应选 gVisor/Kata RuntimeClass（9.1）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 360, '两层 gang（4.1）：Kueue 准入整个 RayCluster 资源，Ray PG 原子预留 bundle —— 两层 all-or-nothing，缺一层部分分配；verl 放置 STRICT_PACK 每节点一 PG', { size: 9 }));
  body.push(cap(36, 378, '官方基准 sync 22.79h → separate_async 14.10h（4.2 已讲）；head 不跑 actor（num-cpus 0）；RayJob submissionMode K8sJobMode（教学配置，非生产配置）', { size: 9 }));
  body.push(cap(36, 396, '分开配置的本质：「算力密集」与「不可信 CPU 密集」两种资源画像分开调度 —— 混在一个池里沙箱 CPU 尖峰挤占训练数据加载 CPU（7.2）', { size: 9 }));
  return scene(720, 414, body, { label: 'RL 集群 R 参考架构 16 GPU 节点 128 GPU 加 CPU 沙箱池 4 节点：控制面 Kueue 两层 gang KubeRay operator verl driver reward router Prometheus，准入整 RayCluster 资源 Ray PG 原子预留 bundle；GPU 数据面 RayCluster rollout 池 64 GPU 8 节点 train 池 48 GPU separate_async，spare 16 守恒 64 加 48 加 16 等于 128；reward 请求到 CPU 沙箱池 SandboxFusion agent-sandbox 编排 warm pool 预启动 n_sbx 6.1 远小于 256 闸，RLVR 代码 reward 沙箱 CPU；weight sync train 每步广播新权重 NCCL group 7B bf16 14GB 每步 25GB/s 下界 0.56s，separate_async sync 与 rollout 重叠 staleness 预算 8，rollout train 须同 DC 跨 DC 撞穿预算；省 RM GPU 11 卡，lite 无 seccomp 多租户选 gVisor Kata；两层 gang 都 all-or-nothing，sync 22.79h separate_async 14.10h，GPU 池 CPU 沙箱池分开配置防 CPU 尖峰挤占' }).svg();
}

/* ============================================================
 * 10.2 §4（afterHeading）— serving 集群 S 参考架构（192 GPU，PD 分离）
 * ============================================================ */
function servingCluster() {
  const UID = 'c10j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['pf', '#ecf0f6', '#dfe6ef'], ['dc', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 26, 'serving 集群 S（24 节点 / 192 GPU）：标准 API + 差异化 EPP/autoscaler —— 三平台收敛到 GIE InferencePool + EPP（6.1）', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 240, h: 180, label: '控制面（CPU 节点 ×3）' }));
  ['KServe controller', 'Gateway API + GIE', 'EPP（llm-d-router）', 'KEDA + Prometheus', 'NVSentinel'].forEach((t, i) => {
    body.push(cap(52, 78 + i * 20, t, { mono: true, size: 9 }));
  });
  body.push(cap(52, 184, 'online 176 + spare 16 = 192', { size: 8.5 }));
  body.push(cap(52, 200, '两租户 PD 分离（8.3 设定）', { size: 8.5 }));

  body.push(zone({ x: 300, y: 44, w: 384, h: 180, label: 'GPU 数据面（InferencePool，online 176）' }));
  body.push(titleCard(UID, 'pf', 316, 76, 170, 44, '#aebcd2', 'prefill pool', 'llm-d.ai/role=prefill', 10, 8.5));
  body.push(titleCard(UID, 'dc', 500, 76, 168, 44, '#cf9d92', 'decode pool', 'role=decode + routing sidecar', 10, 8));
  const pf = { id: 'pf', x: 316, y: 76, w: 170, h: 44, right: [486, 98], left: [316, 98], top: [401, 76], bottom: [401, 120] };
  const dc = { id: 'dc', x: 500, y: 76, w: 168, h: 44, right: [668, 98], left: [500, 98], top: [584, 76], bottom: [584, 120] };
  nodes.push(pf, dc);
  body.push(edge(pf, dc, { nodes, portFrom: pf.right, portTo: dc.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'kv' }));
  body.push(arrowHead(dc.left[0], dc.left[1], 1, 0));
  body.push(cap(493, 132, 'KV：RDMA', { size: 8, anchor: 'middle' }));
  body.push(edge([276, 98], [316, 98], { pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'g' }));
  body.push(arrowHead(316, 98, 1, 0));
  body.push(cap(316, 146, '请求路径：Gateway → ext_proc → EPP（Filter→Score→Pick）→ prefill/decode', { size: 8 }));
  body.push(cap(316, 164, 'KV 传输：RDMA（rdma/ib / SR-IOV / DRA；TCP fallback 慢 ~200-500×）', { size: 8 }));
  body.push(cap(316, 182, '弹性：EPP metrics → Prometheus → KEDA → HPA（0↔1 activation / 1↔N）', { size: 8 }));
  body.push(cap(316, 200, 'token 流从 decode 经 Gateway 直回 client，不再过 EPP（每请求非逐 token）', { size: 8, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 240, w: 316, h: 98, label: '平台选型三选一（都收敛 GIE）' }));
  body.push(cap(52, 274, 'KServe llmisvc：声明式一站式（自动建 Gateway+Pool+EPP）', { size: 8 }));
  body.push(cap(52, 292, 'production-stack：vLLM 原生 helm 细控（routingLogic）', { size: 8 }));
  body.push(cap(52, 310, 'llm-d 原生：最深路由定制（well-lit path）', { size: 8 }));
  body.push(cap(52, 328, '差异收敛到 scoring 插件与 autoscaler（6.1）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 240, w: 316, h: 98, label: '弹性接线（5.2 已讲）' }));
  body.push(cap(384, 274, 'EPP metrics（inflight/queue/saturation）→ Prometheus', { size: 8.5 }));
  body.push(cap(384, 292, '→ KEDA Prometheus scaler（直查，无需 adapter）', { size: 8.5 }));
  body.push(cap(384, 310, '→ KEDA-owned HPA → Deployment/LWS', { size: 8.5 }));
  body.push(cap(384, 328, 'pollingInterval 30s / cooldown 300s（仅 scale-to-0）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 360, 'PD 分离（5.3）：单 InferencePool + role 标签 + decode routing sidecar；llmisvc 七字段 model/template/worker/prefill/router/scaling（教学配置，schema 已核）', { size: 9 }));
  body.push(cap(36, 378, 'SLO 请求路径预算见 §6 分解（TTFT 500ms）；部署路径（Kueue 准入/冷启动）是另一组预算，不可混 —— 三套架构必须分池（批/在线排队差 5 个数量级，§5）', { size: 9 }));
  return scene(720, 396, body, { label: 'serving 集群 S 参考架构 24 节点 192 GPU：控制面 CPU 3 节点 KServe controller Gateway API GIE EPP llm-d-router KEDA Prometheus NVSentinel，online 176 spare 16 两租户 PD 分离；GPU 数据面 InferencePool prefill pool role prefill 到 decode pool role decode routing sidecar KV RDMA；请求路径 Gateway ext_proc EPP Filter Score Pick prefill decode，KV 传输 RDMA rdma ib SR-IOV DRA TCP fallback 慢 200 到 500 倍，弹性 EPP metrics Prometheus KEDA HPA 0 到 1 activation 1 到 N，token 流 decode 经 Gateway 直回 client 不过 EPP 每请求非逐 token；平台三选一 KServe llmisvc 声明式一站式 production-stack helm 细控 llm-d 最深定制都收敛 GIE InferencePool EPP 差异在 scoring autoscaler；KEDA polling 30s cooldown 300s 仅 scale-to-0；llmisvc 七字段教学配置' }).svg();
}

/* ============================================================
 * 10.2 §5（afterHeading）— 资源与成本：分池守恒 + 控制面 <2% + 反比律
 * ============================================================ */
function costBudget() {
  const UID = 'c10k';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']]));
  body.push(cap(36, 26, '资源与成本：分池守恒 + gang 量子化；控制面成本占比全 <2%，TCO 主杠杆是 GPU 利用率而非控制面', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 120, label: '命题 1：C_cap = Σ 各池 + n_spare + n_headroom' }));
  body.push(cap(52, 78, '训练 T：128 + 8 + 8 = 144 ✓', { mono: true, size: 9 }));
  body.push(cap(52, 96, 'RL R：64 + 48 + 16 = 128 ✓', { mono: true, size: 9 }));
  body.push(cap(52, 114, 'serving S：176 + 16 = 192 ✓', { mono: true, size: 9 }));
  body.push(cap(52, 134, 'gang 量子化：n GPU 占 8⌈n/8⌉（节点粒度向上取整）', { size: 8.5 }));
  body.push(cap(52, 152, 'n=60 → 8 节点 64 GPU 损失 4；n=64 损失 0', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 44, w: 316, h: 120, label: '成本计算（c_TCO=13564.5、c_cpu=4000 教学）' }));
  body.push(cap(384, 78, '架构', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(490, 78, '总年成本 USD', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(600, 78, '控制面占比', { size: 8.5, color: 'var(--ink-faint)' }));
  [['T（144 GPU+2 CPU）', '1,961,288', '0.41%'], ['R（128 GPU+6 CPU）', '1,760,256', '1.36%'], ['S（192 GPU+3 CPU）', '2,616,384', '0.46%']].forEach(([a, b, c], i) => {
    const y = 98 + i * 18;
    body.push(cap(384, y, a, { size: 8.5 }));
    body.push(cap(490, y, b, { mono: true, size: 8.5 }));
    body.push(cap(600, y, c, { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(384, 154, 'RL 最高只因沙箱池 4 CPU 节点；GPU 年成本 = n_GPU×c_TCO', { size: 8 }));

  body.push(zone({ x: 36, y: 178, w: 316, h: 104, label: '控制面资源预算（教学值）' }));
  body.push(cap(52, 212, 'DaemonSet（device plugin/DCGM/NPD/monitor）：', { size: 8.5 }));
  body.push(cap(52, 230, '0.4 CPU / 768 Mi 每节点 → GPU 节点 CPU 余量', { size: 8.5 }));
  body.push(cap(52, 248, '边际硬件成本 0（已含在整机折旧 c_TCO）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 266, '集中式 Deployment：12 CPU / 32 Gi 每集群 → 专用 CPU 节点', { size: 8 }));
  body.push(zone({ x: 368, y: 178, w: 316, h: 104, label: 'TCO 主杠杆：反比律（8.3 命题 4）' }));
  body.push(cap(384, 212, '固定成本下 USD/M ∝ 1/u_GPU', { mono: true, size: 9 }));
  body.push(cap(384, 230, 'u_GPU 0.8→0.4：单位成本涨 2.0×（=0.8/0.4）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 248, '1.0→0.4 才是 2.5× —— 远超控制面 1% 优化空间', { size: 8.5 }));
  body.push(cap(384, 266, 'break-even：fleet 0.8446 / 纯 GPU 0.7742（租金 2 USD/GPU-hour）', { size: 8 }));

  body.push(cap(36, 304, '单位成本倍数（条宽 ∝ 倍数，120 px/×）：', { size: 9.5 }));
  body.push(cap(150, 323, '0.8→0.4', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="312" width="240" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(408, 323, '2.0×', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(150, 347, '1.0→0.4', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="336" width="300" height="14" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(468, 347, '2.5×', { mono: true, size: 9 }));

  body.push(sealBox(36, 362, 648, 26));
  body.push(cap(48, 379, '坑：spare 算进 reclaim 池重复计数 —— spare 与 reclaim 不相交（式 1）；colocate 双角色（rollout+train 同卡）GPU 只计一次', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 404, '容量验证（8.3 命题 2）：Σa_i ≤ min(Σq_quota, C_online)；serving Σq_quota=180 > C_online=176 物理约束绑定，超卖 4 GPU（2.27%），撞穿独立 0.41%/相关 2.97%', { size: 9 }));
  body.push(cap(36, 422, '批侧排队与在线排队差 5 个数量级（批 W_q=16h vs 在线 q=0.2s）—— 三套架构必须分池、不能混用一个 quota 的数学理由', { size: 9 }));
  return scene(720, 438, body, { label: '资源与成本：命题 1 分池守恒 C_cap 等于各池 n_GPU 加 spare 加 headroom，训练 128 加 8 加 8 等于 144 RL 64 加 48 加 16 等于 128 serving 176 加 16 等于 192；gang 量子化 n GPU 占 8 上取整 n 除 8，n60 损失 4 n64 损失 0；成本 c_TCO 13564.5 c_cpu 4000 教学，训练总年成本 1961288 占比 0.41% RL 1760256 占比 1.36% serving 2616384 占比 0.46% 全小于 2% RL 最高只因沙箱池 4 CPU 节点；控制面 DaemonSet 0.4 CPU 768Mi 每节点落 GPU 节点余量边际成本 0，集中式 12 CPU 32Gi 专用 CPU 节点；反比律 USD/M 正比 1 除 u_GPU，0.8 到 0.4 涨 2.0 倍 1.0 到 0.4 才 2.5 倍比例条，远超控制面 1% 空间，break-even fleet 0.8446 纯 GPU 0.7742；spare 与 reclaim 不相交防重复计数，colocate 双角色 GPU 计一次；容量双约束 serving 超卖 4 GPU 撞穿 0.41% 2.97%；批在线排队差 5 数量级必须分池' }).svg();
}

/* ============================================================
 * 10.2 §6（afterHeading）— TTFT SLO 逐跳分解（命题 2 排队残差 194ms）
 * ============================================================ */
function sloDecomposition() {
  const UID = 'c10l';
  const body = [];
  body.push(gradDefs(UID, [['ink', '#181b20', '#3a3f47'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['soft', '#c9c4b8', '#b3ada0']]));
  body.push(cap(36, 26, '端到端 TTFT SLO 分解（命题 2）：排队预算 = 残差 —— q_budget = SLO − Σ_fixed，固定分量省 1ms 排队恰增 1ms（1:1）', { size: 11.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, '请求路径：client → ingress/LB → Gateway（Envoy）→ ext_proc → EPP（Filter→Score→Pick）→ 引擎队列 → prefill → KV（RDMA）→ decode 首 token', { mono: true, size: 8 }));

  // 预算条（1.2 px/ms）：gw 4 | epp 2 | prefill 250 | kv 50 | queue 194
  body.push(`<rect class="sig-bar" style="--i:0" x="36" y="64" width="5" height="24" fill="url(#${UID}-ink)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.1" x="41" y="64" width="3" height="24" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="44" y="64" width="300" height="24" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="344" y="64" width="60" height="24" rx="3" fill="url(#${UID}-soft)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.6" x="404" y="64" width="233" height="24" rx="3" fill="#dfa79e"/>`);
  body.push(`<line class="dia-edge dash" x1="404" y1="56" x2="404" y2="96" style="stroke:var(--seal)"/>`);
  body.push(cap(412, 60, 'Σ_fixed = 306ms', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(645, 80, 'SLO 500ms', { size: 8.5 }));
  body.push(cap(36, 106, 't_gw 4ms（ingress 2 + Gateway 1 + hop 1）· t_epp 2ms（Filter→Score→Pick）· t_prefill 250ms（教学分配）', { size: 8.5 }));
  body.push(cap(36, 122, 't_kv 50ms（RDMA，教学分配；250+50=300ms 在 9.1 计算+传输合并 0.3s 份额内拆分）· q_budget 194ms（残差，seal 淡染段）；条宽 1.2 px/ms', { size: 8.5 }));

  body.push(zone({ x: 36, y: 138, w: 316, h: 104, label: '式 (2)(3) + 命题 2' }));
  body.push(cap(52, 172, 't_TTFT = t_gw+t_epp+t_queue+t_prefill+t_kv', { mono: true, size: 8.5 }));
  body.push(cap(52, 190, 'q_budget = 500 − 306 = 194ms ≤ 200（9.1 设定相容）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 208, '可行 iff q_budget ≥ 0；∂q_budget/∂固定分量 = −1（1:1 转移）', { size: 8.5 }));
  body.push(cap(52, 226, '装配结果没有突破单负载 sizing 的预算', { size: 8.5 }));
  body.push(zone({ x: 368, y: 138, w: 316, h: 104, label: '读数 + 反馈容量 sizing' }));
  body.push(cap(384, 172, '网关+EPP 共 6ms，仅占 SLO 1.2% —— 智能路由代价可忽略', { size: 8 }));
  body.push(cap(384, 190, '真正权衡在 prefill+KV（300ms）与排队（194ms）之间', { size: 8.5 }));
  body.push(cap(384, 208, 'prompt 变长 prefill→300ms：q_budget=144ms（收紧 50ms）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 226, '→ 压低可接受 ρ，须扩容/限流（6.3）—— 先分解 SLO 再反解容量', { size: 8 }));

  body.push(zone({ x: 36, y: 256, w: 648, h: 78, label: '两组预算不可混（坑注）' }));
  body.push(cap(52, 290, '请求路径（毫秒级）：式 2 串行分量；部署路径（秒–分钟级）：Kueue 准入 + gang 放置 + 镜像拉取 + checkpoint 加载 —— Kueue 等待不进 TTFT', { size: 8.5 }));
  body.push(cap(52, 310, 'TPOT/ITL 另一组数：EPP 每请求非逐 token，网关开销进 TTFT 不进 TPOT；ITL 50ms 引擎侧保障，token 流不再过 EPP（串进去每 token +2ms = 吃掉 ITL 4%）', { size: 8.5 }));

  body.push(cap(36, 356, '教学值注：prefill 250 + KV 50 = 300ms 是 9.1 计算+传输合并份额内的拆分；首 decode step 计入 prefill/KV 预算余量；SLO 500ms 与排队预算 q=0.2s 均见 inference 9.1', { size: 8.5 }));
  return scene(720, 374, body, { label: '端到端 TTFT SLO 分解命题 2 排队预算残差：请求路径 client ingress LB Gateway Envoy ext_proc EPP Filter Score Pick 引擎队列 prefill KV RDMA decode 首 token 串行延迟相加；式 2 t_TTFT 等于 t_gw 加 t_epp 加 t_queue 加 t_prefill 加 t_kv，预算条 1.2 px 每 ms：gw 4ms ingress2 Gateway1 hop1 epp 2ms prefill 250ms kv 50ms 教学分配 Sigma_fixed 306ms，q_budget 等于 500 减 306 等于 194ms 小于等于 200 与 inference 9.1 设定相容；可行充要 q_budget 大于等于 0，固定分量省 1ms 排队增 1ms 偏导负 1；网关 EPP 共 6ms 占 1.2% 智能路由代价可忽略，prompt 变长 prefill 300ms q_budget 144ms 收紧 50ms 压低 rho 须扩容限流先分解 SLO 再反解容量；部署路径 Kueue 等待不进 TTFT 两组预算不可混；TPOT ITL 另一组数 EPP 每请求非逐 token ITL 50ms 引擎侧保障串 EPP 每 token 加 2ms 吃 4%' }).svg();
}

/* ============================================================
 * 10.2 §7（afterHeading）— 验证清单：三套架构各一张可重算清单
 * ============================================================ */
function verifyChecklist() {
  const UID = 'c10s';
  const body = [];
  body.push(gradDefs(UID, [['t', '#f7edde', '#f0e1c8'], ['r', '#ecf0f6', '#dfe6ef'], ['s', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 26, '部署完怎么验：三套架构各一张可重算清单 —— 每项对应一个独立计算或一个官方字段', { size: 11.5, color: 'var(--ink-soft)' }));

  const cols = [
    ['t', 36, '#cbb98d', '训练 T', ['分池守恒 128+8+8=144（式 1）', 'gang 量子化 8⌈n/8⌉−n', 'checkpoint 存储 W≤τ（3.3）', 'goodput G≥0.95 杠杆（8.2）']],
    ['r', 252, '#aebcd2', 'RL R', ['两层 gang Kueue+PG（4.1）', '沙箱并发 n_sbx≪256 闸（4.4）', 'weight sync 带宽下界（4.3）']],
    ['s', 468, '#cf9d92', 'serving S', ['撞穿概率 0.41%/2.97%（8.3）', 'SLO 闭合 Σ=500ms（式 2/3）', 'break-even 0.8446（8.3）']],
  ];
  cols.forEach(([g, x, stroke, name, items]) => {
    body.push(gradCard(UID, g, x, 56, 200, 150, stroke));
    body.push(`<text class="dia-title" x="${x + 16}" y="80" font-size="12">${name}</text>`);
    items.forEach((t, i) => body.push(cap(x + 16, 100 + i * 18, t, { size: 8 })));
  });

  body.push(zone({ x: 36, y: 222, w: 648, h: 64, label: '三套共同项 + 验证纪律' }));
  body.push(cap(52, 254, '控制面成本占比 <2%（§5 表重算）；凡前面已给数字只代入不重推，重算用 8.3/4.4 精确值（舍入注见 8.3 §3）', { size: 8.5 }));
  body.push(cap(52, 272, '教学配置标「教学用，非生产配置」，结构核对对照已核 CRD schema（3.1/4.1/5.1）；真实部署须 kubectl dry-run + 监控核对', { size: 8.5 }));
  body.push(cap(36, 308, '教学配置的验证方式 = Python 重算数值 + yaml 结构核对（不要求真实集群部署）', { size: 9 }));
  return scene(720, 324, body, { label: '验证清单三套架构各一张可重算清单：训练 T 分池守恒 128 加 8 加 8 等于 144 式 1、gang 量子化 8 上取整 n 除 8 减 n、checkpoint 存储 W 小于等于 τ 3.3、goodput G 大于等于 0.95 杠杆 8.2；RL R 两层 gang Kueue 加 PG 4.1、沙箱并发 n_sbx 远小于 256 闸 4.4、weight sync 带宽下界 4.3；serving S 撞穿概率 0.41% 2.97% 8.3、SLO 闭合 Σ 等于 500ms 式 2 3、break-even 0.8446 8.3；三套共同控制面成本占比小于 2% §5 表重算，前面已给数字只代入不重推用 8.3 4.4 精确值，教学配置标教学用非生产配置结构核对已核 CRD schema，真实部署 kubectl dry-run 加监控核对；教学验证 Python 重算加 yaml 核对' }).svg();
}

/* ============================================================
 * 10.3 §1（afterHeading）— 三平台层边界：载体 vs 运行时（两层正交可组合）
 * ============================================================ */
function layerBoundary() {
  const UID = 'c10m';
  const body = [];
  body.push(gradDefs(UID, [['wl', '#f3f1ea', '#e7e3d8'], ['rt', '#ecf0f6', '#dfe6ef'], ['car', '#f7edde', '#f0e1c8']]));
  body.push(cap(36, 26, 'K8S/Ray/Slurm 不在同一层：载体（资源编排）vs 运行时（分布式计算）—— 两层正交可组合，「K8S vs Ray」是两个独立决策', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 58, label: 'workload 层' }));
  [['训练（torchrun）', 52, 180], ['RL（verl driver）', 252, 180], ['serving（vLLM）', 452, 216]].forEach(([t, x, w]) => {
    body.push(gradCard(UID, 'wl', x, 70, w, 24, '#c6c0af', 6));
    body.push(cap(x + w / 2, 86, t, { size: 9, anchor: 'middle', color: 'var(--ink)' }));
  });
  body.push(zone({ x: 36, y: 118, w: 648, h: 74, label: '分布式运行时层（可选）' }));
  body.push(cap(52, 152, 'Ray：task/actor/PG —— Python-native，逻辑资源（或 torchrun / MPI，不经 Ray）', { size: 9 }));
  body.push(cap(52, 172, '逻辑资源不限制物理用量（官方逐字）：num_cpus=1 只是准入计数，隔离须靠载体', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 36, y: 208, w: 648, h: 74, label: '资源/容器编排层（载体，三选一）' }));
  [['K8S（+Volcano/Kueue）', 52, 200, 'Pod/CRD/gang/quota'], ['Slurm', 272, 180, 'job/TRES · fairshare=承诺−已用'], ['云 API/裸金属', 472, 196, '（Ray autoscaler）']].forEach(([t, x, w, s]) => {
    body.push(gradCard(UID, 'car', x, 234, w, 38, '#cbb98d', 6));
    body.push(cap(x + w / 2, 250, t, { size: 9, anchor: 'middle', color: 'var(--ink)' }));
    body.push(cap(x + w / 2, 264, s, { size: 8, anchor: 'middle' }));
  });
  [142, 342, 560].forEach((x, i) => {
    body.push(edge([x, 102], [x, 118], { pulse: true, dur: 0.8, delay: i * 0.25, uid: UID, eid: `u${i}` }));
    body.push(arrowHead(x, 118, 0, 1));
    body.push(edge([x, 192], [x, 208], { pulse: true, dur: 0.8, delay: 0.8 + i * 0.25, uid: UID, eid: `d${i}` }));
    body.push(arrowHead(x, 208, 0, 1));
  });

  body.push(zone({ x: 36, y: 298, w: 316, h: 98, label: '两层组合（不互相绑定）' }));
  body.push(cap(52, 332, 'KubeRay = Ray on K8S', { mono: true, size: 9 }));
  body.push(cap(52, 350, 'srun+pyxis = Ray on Slurm（OpenRLHF 官方路径）', { size: 8.5 }));
  body.push(cap(52, 368, 'SkyPilot = Ray on 云 API（verl 路径）', { size: 8.5 }));
  body.push(cap(52, 386, 'K8S 上可跑 torchrun 不经 Ray（10.2 训练架构）', { size: 8.5 }));
  body.push(zone({ x: 368, y: 298, w: 316, h: 98, label: '同名不同义（必须带平台限定）' }));
  body.push(cap(384, 332, 'Slurm「gang」= timeslice 超卖（交替 suspend）', { size: 8.5 }));
  body.push(cap(384, 350, '≠ K8S all-or-nothing 同启（批语义等资源全分配才启动）', { size: 8 }));
  body.push(cap(384, 368, 'Slurm fairshare = 承诺−已用（usage-based）', { size: 8.5 }));
  body.push(cap(384, 386, '≠ DRF 主导份额 max-min（2.4）—— 同叫「公平」算法不同', { size: 8, color: 'var(--seal-deep)' }));

  body.push(cap(36, 414, '选型最常见的错误：把「K8S vs Ray」当一个决策 —— 它是两个独立决策：先定载体（团队技能与规模），再定运行时（workload）', { size: 9 }));
  body.push(cap(36, 430, 'HPC/MPI 团队选 Slurm 迁移成本低，云原生团队选 K8S；Python-native RL 选 Ray，传统分布式训练选 torchrun/MPI（两层不互相绑定）', { size: 9 }));
  body.push(cap(36, 446, 'Ray 逻辑资源边界反例：两个 actor 各报 0.5 GPU 却都打满整卡互相干扰（7.2）—— 分数 GPU num_gpus_per_actor=0.25 只能是逻辑计数（4.2）', { size: 9 }));
  body.push(cap(36, 462, 'Slurm「gang」专指 timeslice 超卖，heterogeneous 作业被排除在外；写选型表时「gang」一词必须带平台限定（§1 坑注）', { size: 9 }));
  return scene(720, 472, body, { label: '三平台层边界 K8S Ray Slurm 不在同一层：workload 层训练 torchrun RL verl driver serving vLLM；分布式运行时层可选 Ray task actor PG Python-native 逻辑资源或 torchrun MPI 不经 Ray，逻辑资源不限制物理用量官方逐字 num_cpus 1 只是准入计数隔离靠载体；资源容器编排层载体三选一 K8S Volcano Kueue Pod CRD gang quota、Slurm job TRES fairshare 承诺减已用、云 API 裸金属 Ray autoscaler；两层正交可组合 KubeRay Ray on K8S srun pyxis Ray on Slurm OpenRLHF SkyPilot Ray on 云 API verl，K8S 可跑 torchrun 不经 Ray；Slurm gang 是 timeslice 超卖交替 suspend 不等于 K8S all-or-nothing 同启，fairshare 承诺减已用 usage-based 不等于 DRF 主导份额 max-min；选型两个独立决策先定载体团队技能规模再定运行时 workload；Ray 逻辑资源反例两 actor 各报 0.5 打满整卡干扰，分数 GPU 0.25 只能逻辑计数' }).svg();
}

/* ============================================================
 * 10.3 §2（afterHeading）— MultiKueue 整作业派发 + gang 碎片（命题 1，k32 损 40%）
 * ============================================================ */
function multikueueGang() {
  const UID = 'c10n';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['mg', '#ecf0f6', '#dfe6ef'], ['wa', '#ecf2ec', '#dfe9df'], ['wb', '#f3f1ea', '#e7e3d8'], ['wc', '#f3f1ea', '#e7e3d8'], ['warm', '#cbb98d', '#b3a077'], ['soft', '#c9c4b8', '#b3ada0']]));
  body.push(cap(36, 26, 'MultiKueue 整作业派发（gang 不跨集群）：U(k) = Σ f_i·1[f_i≥k] ≤ Σf_i；k=32 碎片损失 40%，与统计复用是相反的力', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(titleCard(UID, 'mg', 36, 52, 170, 56, '#aebcd2', 'manager 集群', 'Workload k=32 · dispatcher AllAtOnce', 10, 8));
  body.push(titleCard(UID, 'wa', 360, 44, 150, 44, '#a9bfa9', 'worker A', 'free=48 ≥ 32 ✓ admit', 10, 8.5));
  body.push(titleCard(UID, 'wb', 360, 100, 150, 44, '#c6c0af', 'worker B', 'free=24 < 32 ✗', 10, 8.5));
  body.push(titleCard(UID, 'wc', 360, 156, 150, 44, '#c6c0af', 'worker C', 'free=8 < 32 ✗', 10, 8.5));
  const mg = { id: 'mg', x: 36, y: 52, w: 170, h: 56, right: [206, 80], left: [36, 80], top: [121, 52], bottom: [121, 108] };
  const wa = { id: 'wa', x: 360, y: 44, w: 150, h: 44, right: [510, 66], left: [360, 66], top: [435, 44], bottom: [435, 88] };
  const wb = { id: 'wb', x: 360, y: 100, w: 150, h: 44, right: [510, 122], left: [360, 122], top: [435, 100], bottom: [435, 144] };
  const wc = { id: 'wc', x: 360, y: 156, w: 150, h: 44, right: [510, 178], left: [360, 178], top: [435, 156], bottom: [435, 200] };
  nodes.push(mg, wa, wb, wc);
  [[wa, false, 0], [wb, true, 0.2], [wc, true, 0.4]].forEach(([w, dash, dl], i) => {
    body.push(edge(mg, w, { nodes, portFrom: mg.right, portTo: w.left, pulse: !dash, dash, dur: 1.0, delay: dl, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(w.left[0], w.left[1], 1, 0));
  });
  body.push(cap(230, 60, '副本', { size: 8.5 }));
  body.push(cap(530, 66, 'first-admit-wins：A 先 admit', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(530, 84, '→ 删 B/C 副本 + 建 Job', { size: 8.5 }));
  body.push(cap(530, 102, '32-GPU gang 整体落 A', { size: 8.5 }));
  body.push(cap(530, 120, 'B/C 的 24+8=32 GPU 用不上', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 128, 'beta since v0.9（非 GA）；manager 不能兼作自身 worker', { size: 8 }));
  body.push(cap(36, 144, 'Dispatcher 三档：AllAtOnce（默认）/Incremental/External', { size: 8 }));
  body.push(cap(36, 160, '支持 Job/JobSet/Kubeflow/KubeRay/MPIJob/LWS/Deployment', { size: 8 }));
  body.push(cap(36, 184, '流程：QuotaReservation → 候选副本 → 先 admit 建 Job、删其余 → 同步 → 清理', { size: 8 }));

  body.push(cap(36, 208, '三集群空闲 GPU（条宽 ∝ 卡数，4 px/卡；虚线 = gang 门槛 k=32）：', { size: 9.5 }));
  [['A 48', 192, 'warm'], ['B 24', 96, 'soft'], ['C 8', 32, 'soft']].forEach(([lab, w, fill], i) => {
    const y = 216 + i * 24;
    body.push(cap(112, y + 11, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="120" y="${y}" width="${w}" height="14" rx="3" fill="url(#${UID}-${fill})"/>`);
  });
  body.push(`<line class="dia-edge dash" x1="248" y1="212" x2="248" y2="282" style="stroke:var(--seal)"/>`);
  body.push(cap(252, 292, 'k=32：只有 A 够门槛', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 306, w: 316, h: 120, label: '命题 1 代入：f=(48,24,8)，Σf=80' }));
  body.push(cap(52, 340, 'k', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(120, 340, 'U(k)', { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(230, 340, '损失 (Σf−U)/Σf', { size: 8.5, color: 'var(--ink-faint)' }));
  [['32', '48（仅 A）', '40%'], ['16', '72（A+B）', '10%'], ['8', '80（全部）', '0%']].forEach(([k, u, l], i) => {
    const y = 360 + i * 18;
    body.push(cap(52, y, k, { mono: true, size: 8.5 }));
    body.push(cap(120, y, u, { mono: true, size: 8.5 }));
    body.push(cap(230, y, l, { mono: true, size: 8.5, color: i === 0 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 418, '等号 iff 每个 f_i=0 或 f_i≥k；gang 越大碎片损失越重', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(zone({ x: 368, y: 306, w: 316, h: 120, label: '两种相反的力 + 跨 DC 边界' }));
  body.push(cap(384, 340, '统计复用（8.3）：方差合并 σ_tot=√(Σσ_i²)', { size: 8.5 }));
  body.push(cap(384, 358, '独立需求错峰、聚合省容量', { size: 8.5 }));
  body.push(cap(384, 376, 'gang 不可分性：大作业用不上分散空闲', { size: 8.5 }));
  body.push(cap(384, 394, '联邦净收益 = 复用红利 − gang 碎片损失', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 412, 'gang/weight sync 须单 DC（α-β：跨 DC α 跳到数十 ms）', { size: 8 }));

  body.push(cap(36, 448, 'serving 跨集群路由走 GIE InferencePoolImport（alpha since v1.1.0）：跨 DC RTT 进 TTFT t_gw 预算（10.2），只适合 failover/overflow，不适合延迟敏感主路径', { size: 9 }));
  body.push(cap(36, 466, '联邦不是「把资源池变大」，而是「把作业派到合适的池」：MultiKueue 价值在跨集群配额借用与故障切换，不在把一个大 gang 摊到多个集群 —— 集合通信跨 DC 做不到', { size: 9 }));
  body.push(cap(36, 484, 'RL weight sync 跨 DC 带宽骤降撞穿 staleness 预算（10.2 §3）—— weight_update 服务也须单 DC；按作业 gang 尺寸分布估净收益，不能只算统计复用红利', { size: 9 }));
  return scene(720, 500, body, { label: 'MultiKueue 整作业派发 gang 不跨集群命题 1：manager 集群 Workload k32 dispatcher AllAtOnce 发副本到 worker A free48 B free24 C free8，只有 free 大于等于 k 能 admit，A 48 大于等于 32 先 admit first-admit-wins 删 B C 副本建 Job，32-GPU gang 整体落 A，B C 的 24 加 8 等于 32 GPU 用不上；空闲比例条 48 24 8 对门槛 k32 虚线只有 A 够；U(k) 等于 Σ f_i 乘指示 f_i 大于等于 k 小于等于 Σf_i，等号当且仅当每个 f_i 等于 0 或大于等于 k；k32 U48 损 40% k16 U72 损 10% k8 U80 损 0%，gang 越大碎片损失越重；统计复用方差合并 σ 平方和开根号独立需求错峰聚合省容量与 gang 不可分性是相反的力，联邦净收益等于复用红利减碎片损失；beta v0.9 非 GA manager 不兼 worker，Dispatcher AllAtOnce Incremental External；gang weight sync 须单 DC α-β 跨 DC α 数十 ms，InferencePoolImport alpha 仅 failover overflow，跨 DC RTT 进 TTFT t_gw 预算' }).svg();
}

/* ============================================================
 * 10.3 §3（afterHeading）— 四条演进线（押注 vs 等，API GA ≠ 特性 GA）
 * ============================================================ */
function evolutionTrends() {
  const UID = 'c10o';
  const body = [];
  body.push(gradDefs(UID, [['t1', '#ecf0f6', '#dfe6ef'], ['t2', '#ecf2ec', '#dfe9df'], ['t3', '#f5efe2', '#ece4d0'], ['t4', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 26, '四条演进线（官方版本锚）：分清「API GA」与「特性 GA」—— 押注标准化接口，等缺失特性', { size: 12, color: 'var(--ink-soft)' }));

  const trends = [
    [44, 't1', '#aebcd2', '① DRA 替代 device plugin —— GA 1.34、v1.35 起 gate 固定为开', '四 kinds 结构化分配；DRAExtendedResource GA 1.37 桥接存量 nvidia.com/gpu', '押注：新集群可评估 DRA 轨', '等：DRA 抢占缺失、DynamicMIG/MPS 仍 alpha；双轨互斥，批抢占依赖重暂留 device-plugin 轨'],
    [124, 't2', '#a9bfa9', '② Gateway API 标准化 —— InferencePool v1 GA（since v1.0.0）', '迁移计划：API+conformance → Gateway API repo，EPP+scoring → llm-d-router', '押注：路由 API 押 InferencePool/HTTPRoute 标准', '等：EPP 实现可换（生产 scoring 在 llm-d-router，lwepp 仅 round-robin 参考）'],
    [204, 't3', '#cbb98d', '③ sandbox 标准化 —— agent-sandbox v1.0.12 / API v1beta1', '四 CRD first-class；orchestrator 非隔离实现（RuntimeClass 委托 gVisor/Kata）', '押注：生命周期接口押 agent-sandbox CRD', '等：Auto Suspend/Resume 仍 Planned；PSS FAQ 无统一 sandboxed profile，隔离实现仍差异化'],
    [284, 't4', '#cf9d92', '④ 原生 gang 上游化 —— Workload/PodGroup beta v1.37（gate 默认关）', 'CompositePodGroup 层级 gang alpha；「原生无 gang」旧叙事须改写', '押注：gang 语义会逐步进原生', '等：配额/DRF/MultiKueue 仍是批调度器护城河，短期不可替代'],
  ];
  trends.forEach(([y, g, stroke, title, sub, bet, wait]) => {
    body.push(gradCard(UID, g, 36, y, 648, 72, stroke, 8));
    body.push(cap(52, y + 18, title, { size: 10, color: 'var(--ink)' }));
    body.push(cap(52, y + 36, sub, { size: 8.5 }));
    body.push(cap(52, y + 56, bet, { size: 8.5, color: 'var(--seal-deep)' }));
    body.push(cap(330, y + 56, wait, { size: 8 }));
  });

  body.push(sealBox(36, 368, 648, 26));
  body.push(cap(48, 385, '坑：把 beta/alpha 特性当 GA 押注 —— DRA GA 但抢占缺失致批作业无法让路；MultiKueue 默认开 ≠ GA（beta v0.9）；InferencePoolImport alpha', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 410, '押注前逐条对官方 feature-gate 表：分清「API GA」与「特性 GA」；版本状态是选型的硬锚（10.2 平台版本 pin tag 同纪律）', { size: 9 }));
  return scene(720, 424, body, { label: '四条演进线官方版本锚分清 API GA 与特性 GA：①DRA 替代 device plugin GA 1.34 v1.35 起 gate 固定为开四 kinds 结构化分配 DRAExtendedResource GA 1.37 桥接 nvidia.com/gpu，押注新集群评估 DRA 轨，等 DRA 抢占缺失 DynamicMIG MPS 仍 alpha 双轨互斥批抢占依赖重暂留 device-plugin；②Gateway API 标准化 InferencePool v1 GA since v1.0.0 迁移 API conformance 到 Gateway API repo EPP scoring 到 llm-d-router，押注路由 API 标准，等 EPP 实现可换 lwepp 仅 round-robin 参考；③sandbox 标准化 agent-sandbox v1.0.12 API v1beta1 四 CRD first-class orchestrator 非隔离 RuntimeClass 委托，押注生命周期接口，等 Auto Suspend Resume Planned PSS 无统一 sandboxed profile；④原生 gang 上游化 Workload PodGroup beta v1.37 gate 默认关 CompositePodGroup alpha，押注 gang 进原生，等配额 DRF MultiKueue 批调度器护城河；坑 beta alpha 当 GA 押注 DRA 抢占缺失 MultiKueue beta v0.9 InferencePoolImport alpha，逐条对 feature-gate 表' }).svg();
}

/* ============================================================
 * 10.3 §4（afterHeading）— 选型两步：硬需求 0-1 筛 → 四轴加权
 * ============================================================ */
function selectionDecision() {
  const UID = 'c10p';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['soft', '#c9c4b8', '#b3ada0']]));
  body.push(cap(36, 26, '选型两步：硬需求 0-1 筛先（不满足直接出局）→ 四轴加权打分 —— agent sandbox 硬筛已定胜负，无需打分', { size: 11.5, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 316, h: 152, label: '第一步：硬需求 0-1 筛（agent sandbox 例）' }));
  body.push(cap(52, 78, '硬需求', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(200, 78, 'K8S', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(248, 78, 'Ray', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(296, 78, 'Slurm', { size: 8.5, color: 'var(--ink-faint)' }));
  [['不可信隔离（VM/app-kernel）', '✓', '✗', ''], ['boot ≤200ms（warm 92ms）', '✓', '依赖载体', '✗'], ['claim 吞吐 100/s（分片 2 池）', '✓', '✗', '✗']].forEach(([name, k, r, s], i) => {
    const y = 98 + i * 20;
    body.push(cap(52, y, name, { size: 8 }));
    body.push(cap(200, y, k, { size: 8.5, color: 'var(--ink)' }));
    body.push(cap(248, y, r, { size: r === '依赖载体' ? 7.5 : 8.5, color: r === '✗' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(296, y, s, { size: 8.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 162, 'K8S 全过，Ray/Slurm 各至少一条不过 —— 硬筛定胜负', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 180, '100/s 需 ⌈100/85⌉=2 池（sustained 70-85/s/pool，9.2）', { size: 8 }));
  body.push(zone({ x: 368, y: 44, w: 316, h: 152, label: '第二步：四轴加权（RL 选载体，权重教学）' }));
  body.push(cap(384, 78, '载体', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(468, 78, '生态.30', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(516, 78, '弹性.25', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(564, 78, '隔离.25', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(612, 78, '调度.20', { size: 8, color: 'var(--ink-faint)' }));
  body.push(cap(656, 78, '分', { size: 8.5, color: 'var(--ink-faint)' }));
  [['K8S+KubeRay', '4', '5', '5', '3', '4.30'], ['Slurm+Ray', '4', '2', '3', '4', '3.25'], ['裸金属 Ray', '3', '2', '1', '5', '2.65']].forEach(([name, a, b, c, d, s], i) => {
    const y = 98 + i * 20;
    body.push(cap(384, y, name, { size: 8 }));
    [a, b, c, d].forEach((v, j) => body.push(cap(476 + j * 48, y, v, { mono: true, size: 8.5 })));
    body.push(cap(652, y, s, { mono: true, size: 8.5, color: i === 0 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(384, 162, 'K8S 领先 1.05 —— 权重 ±0.1 扰动不翻排名', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 180, '调度延迟轴是部署路径秒级（KEDA 30s/resize 60s），批 RL 不敏感 → 权重低', { size: 7.5 }));

  body.push(cap(36, 214, '加权分对比（条宽 ∝ 分，100 px/分）：', { size: 9.5 }));
  [['K8S+KubeRay', 430, 'seal', '4.30'], ['Slurm+Ray', 325, 'warm', '3.25'], ['裸金属 Ray', 265, 'soft', '2.65']].forEach(([lab, w, fill, val], i) => {
    const y = 222 + i * 24;
    body.push(cap(150, y + 11, lab, { mono: true, size: 9, anchor: 'end', color: i === 0 ? 'var(--seal-deep)' : undefined }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${w}" height="14" rx="3" fill="url(#${UID}-${fill})"/>`);
    body.push(cap(160 + w + 8, y + 11, val, { mono: true, size: 9, color: i === 0 ? 'var(--seal-deep)' : undefined }));
  });

  body.push(zone({ x: 36, y: 296, w: 648, h: 122, label: '选型决策表（workload × 团队 × 规模）' }));
  body.push(cap(52, 330, 'workload', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(180, 330, '小团队/小规模', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(400, 330, '大团队/大规模', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(580, 330, '关键硬需求', { size: 8.5, color: 'var(--ink-faint)' }));
  [
    ['大规模预训练', 'Slurm（HPC 现成）或 K8S+Volcano', 'K8S+Kueue+Trainer+NVSentinel', 'gang+故障编排'],
    ['RL 后训练', '裸金属 Ray / Slurm+Ray', 'K8S+KubeRay+verl', '两层 gang+沙箱隔离'],
    ['在线 serving', 'K8S+production-stack', 'K8S+KServe llmisvc+GIE+EPP', '请求路径 SLO+弹性'],
    ['agent sandbox', '托管（E2B）', 'K8S+agent-sandbox+warm pool', '不可信隔离+boot 预算'],
  ].forEach(([w, s, l, h], i) => {
    const y = 350 + i * 18;
    body.push(cap(52, y, w, { size: 8 }));
    body.push(cap(180, y, s, { size: 8 }));
    body.push(cap(400, y, l, { size: 8 }));
    body.push(cap(580, y, h, { size: 8 }));
  });

  body.push(cap(36, 440, '规模轴机制：MTBF_fleet = M1/n_GPU（8.2）—— 128 卡作业 MTBF≈1.28×10⁶s（约 15 天），16384 卡 fleet ≈10⁴s（约 2.8h）', { size: 9 }));
  body.push(cap(36, 456, '规模扩 128 倍、故障间隔缩 128 倍 —— 故障编排从「可选」变「刚需」，大规模必须上 NVSentinel/JobSet 自动恢复（3.4）而非人工', { size: 9 }));
  body.push(cap(36, 472, '团队轴：HPC/MPI 经验团队选 Slurm 迁移成本低，云原生团队选 K8S —— 生态打分的现实锚；生态轴最硬证据 = 框架原生路径', { size: 9 }));
  body.push(cap(36, 488, 'verl=SkyPilot+CI RayJob / OpenRLHF=srun+pyxis / AReaL=local/ray/slurm 三后端 —— RL 框架原生层是 Ray，K8S/Slurm 是载体，框架已用脚投票', { size: 9 }));
  body.push(cap(36, 504, '小规模：控制面成本占比虽 <2% 但运维人力是固定成本，托管/现成 HPC 省人；大规模：多租户配额与混部利用率成刚需，K8S 栈才摊得薄', { size: 9 }));
  return scene(720, 518, body, { label: '选型两步硬需求 0-1 筛先四轴加权后：agent sandbox 例不可信隔离 VM app-kernel K8S ✓ RuntimeClass gVisor Kata Ray ✗ 逻辑资源无隔离 Slurm ✗ cgroup 共享内核，boot 小于等于 200ms K8S ✓ warm 92ms Ray 依赖载体 Slurm ✗ 无 warm pool，claim 100/s K8S ✓ 分片 2 池 Ray Slurm ✗，K8S 全过 Ray Slurm 各至少一条不过硬筛定胜负无需打分，100/s 需上取整 100 除 85 等于 2 池；RL 选载体四轴权重教学生态 0.30 弹性 0.25 隔离 0.25 调度 0.20，K8S+KubeRay 4 5 5 3 加权 4.30 Slurm+Ray 4 2 3 4 得 3.25 裸金属 Ray 3 2 1 5 得 2.65 比例条，领先 1.05 权重 ±0.1 不翻排名，调度延迟轴部署路径秒级批 RL 不敏感权重低；决策表大规模预训练小 Slurm 或 K8S Volcano 大 K8S Kueue Trainer NVSentinel，RL 后训练小裸金属 Ray Slurm Ray 大 K8S KubeRay verl，在线 serving 小 production-stack 大 KServe llmisvc GIE EPP，agent sandbox 小托管 E2B 大 agent-sandbox warm pool；规模轴 MTBF fleet M1 除 n_GPU 128 卡 15 天 16384 卡 2.8h 故障编排刚需；团队轴 HPC Slurm 云原生 K8S 生态框架原生路径 verl SkyPilot OpenRLHF srun pyxis AReaL 三后端' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    replacesBlock: 0,
    title: '接线全景：控制面经 apiserver/etcd 间接联动（不点对点）· 观测/治理两条接线 · 数据面只执行不决策',
    svg: wiringPanorama,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    replacesBlock: 1,
    title: '接口闭环五段：Allocate gRPC / CRD watch+bind / ext_proc / PromQL / node condition+CEL · reconcile 范式',
    svg: interfaceLoop,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    replacesBlock: 2,
    title: '故障联动 R 六环：15/30/60/120/10/60=295s · allow-completion · 熔断 50%/5min · 绑定环 29.3s',
    svg: faultChain,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    replacesBlock: 3,
    title: 'RL 闭环：rollout→reward→sandbox→train→weight sync · 吞吐取三级最小 · n_sbx<6.1 成瓶颈',
    svg: rlLoop,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    replacesBlock: 4,
    title: '依赖图（命题 2）：控制面故障不杀已运行数据面（kubelet 缓存）—— 但阻断恢复闭环',
    svg: dependencyGraph,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    afterHeading: /^### 4\.2 /,
    title: '弹性闭环：KEDA 管 0↔1、HPA 管 1↔N · 训练侧 membership change 全停重启 · 30s/300s 决策周期',
    svg: elasticLoop,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    afterHeading: /^### 5\.1 /,
    title: '串联吞吐瓶颈（命题 1）：min(290,70)=70 → 2048/70=29.3s · 创建侧≠绑定侧',
    svg: serialBottleneck,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/01-component-linkage-panorama',
    afterHeading: /^## 6\. /,
    title: '最终一致（式 2）：T_wire=Σ(L/2+p_rec/2+a) 期望 11.0s/上界 14.0s · 中间态合法 · watch lag 非零',
    svg: eventualConsistency,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 1\. /,
    title: '三套参考架构几何：144/128/192 GPU 分池比例条 · spare/headroom 单列 · 版本 pin tag',
    svg: threeArch,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 2\. /,
    title: '训练集群 T（18 节点/144 GPU）：Kueue+Volcano+Trainer/JobSet+NVSentinel · 分池 128+8+8 · gang n=60 损 4',
    svg: trainCluster,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 3\. /,
    title: 'RL 集群 R（128 GPU+CPU 沙箱池 ×4）：两层 gang Kueue+PG · rollout 64/train 48 · weight sync 须同 DC',
    svg: rlCluster,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 4\. /,
    title: 'serving 集群 S（24 节点/192 GPU）：三平台收敛 GIE Pool+EPP · PD role+sidecar · KV RDMA · token 不过 EPP',
    svg: servingCluster,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 5\. /,
    title: '资源与成本：分池守恒 144/128/192 · 控制面 0.41/1.36/0.46%（<2%）· 反比律 0.8→0.4=2.0×',
    svg: costBudget,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 6\. /,
    title: 'TTFT 分解（命题 2）：Σ_fixed=306ms → q_budget=194ms 残差 1:1 · gw+EPP 1.2% · Kueue 等待不进 TTFT',
    svg: sloDecomposition,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/02-end-to-end-cluster-builds',
    afterHeading: /^## 7\. /,
    title: '验证清单：三套架构各一张可重算清单 · 教学配置 Python 重算 + yaml 核对',
    svg: verifyChecklist,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/03-cluster-selection-evolution',
    afterHeading: /^## 1\. /,
    title: '三平台层边界：载体（K8S/Slurm/云）vs 运行时（Ray/torchrun）正交 · Ray 逻辑不隔离 · Slurm gang=timeslice',
    svg: layerBoundary,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/03-cluster-selection-evolution',
    afterHeading: /^## 2\. /,
    title: 'MultiKueue gang 碎片（命题 1）：U(k)=Σf_i·1[f_i≥k] · k=32 损 40% · first-admit-wins · 与统计复用反向',
    svg: multikueueGang,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/03-cluster-selection-evolution',
    afterHeading: /^## 3\. /,
    title: '四条演进线：DRA GA 1.34（抢占缺失）/ Pool v1 GA / sandbox v1beta1 / 原生 gang beta · 押注 vs 等',
    svg: evolutionTrends,
  },
  {
    dim: 'cluster',
    slug: '10-production-integration/03-cluster-selection-evolution',
    afterHeading: /^## 4\. /,
    title: '选型两步：硬需求 0-1 筛（K8S 全过）→ 四轴加权 4.30/3.25/2.65（±0.1 不翻）· 100/s 需 2 池',
    svg: selectionDecision,
  },
];