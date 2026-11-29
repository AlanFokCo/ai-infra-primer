// cluster P1（01-gpu-resource-model）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 gpu-p01.mjs（纸面手稿 + 朱砂印章红）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W1 P1 review fix round 1 闭环后产图）：caption 与章正文同步——
// CDI containerEdits schema 七项（SPEC.md@v1.1.2，prose 四类列举滞后）/ 拓扑序见证 σ 九边 /
// allocatable = 健康通告设备数（GPU 无系统预留）/ DRA GA 1.34 锁 1.35。
// census：1.1 block0 注册-ListAndWatch-Allocate 流程 / block1 CDI 注入两路；
//         1.2 block0 三策略设备视图；1.3 block0 DRA 六步流程 / block1 IMEX 五步链；
//         1.4 block0 运行时栈两代注入 / block1 组件依赖 DAG。
// 签名插入：1.1 §5 资源账 / 1.2 §7 隔离-利用率权衡 / 1.3 §4 NUMA 准入 / 1.4 §3 双轨互斥。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu 先例）。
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
 * 1.1 §4（block 0）— device plugin 分配流程：注册 / ListAndWatch / Allocate
 * ============================================================ */
function devicePluginFlow() {
  const UID = 'c1a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'device plugin 框架：Registration / ListAndWatch / Allocate（Stable v1.26 · API v1beta1）', { size: 12, color: 'var(--ink-soft)' }));

  const kl = node({ id: 'kl', x: 36, y: 44, w: 200, h: 52, role: 'op', title: 'kubelet', sub: '导出 Registration gRPC 服务', titleSize: 13, subSize: 8.5 });
  const pl = node({ id: 'pl', x: 484, y: 44, w: 200, h: 52, role: 'proj', title: 'NVIDIA device plugin', sub: 'DaemonSet · v0.20.2', titleSize: 12, subSize: 8.5 });
  nodes.push(kl, pl); body.push(kl.svg, pl.svg);

  // 生命线
  body.push(`<path class="dia-edge dash" d="M 136 96 V 296"/>`);
  body.push(`<path class="dia-edge dash" d="M 584 96 V 296"/>`);

  // ① Registration：plugin → kubelet
  body.push(cap(360, 120, '① Registration（plugin 主动发起）：socket 名 + API v1beta1 + ResourceName', { size: 9.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge strong" d="M 584 128 H 136"/>`);
  body.push(pathPulse('M 584 128 H 136', { dur: 1.5, delay: 0 }));
  body.push(arrowHead(136, 128, -1, 0));
  body.push(cap(360, 142, 'ResourceName = nvidia.com/gpu · socket 路径硬编码 /var/lib/kubelet/device-plugins', { mono: true, size: 8, anchor: 'middle' }));

  // ② ListAndWatch：server stream
  body.push(cap(360, 164, '② ListAndWatch（server stream 长连接）：设备列表 8×H100 healthy', { size: 9.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge strong" d="M 584 172 H 136"/>`);
  body.push(pathPulse('M 584 172 H 136', { dur: 1.5, delay: 0.4 }));
  body.push(arrowHead(136, 172, -1, 0));
  body.push(cap(360, 186, '状态变化即推送（unhealthy / 设备消失）—— 推送式而非轮询式', { size: 8.5, anchor: 'middle' }));

  // ③ Allocate：kubelet → plugin，返回注入指令
  body.push(cap(360, 214, '③ Allocate（容器创建时，逐容器调用）', { size: 9.5, anchor: 'middle' }));
  body.push(`<path class="dia-edge strong" d="M 136 222 H 584"/>`);
  body.push(pathPulse('M 136 222 H 584', { dur: 1.4, delay: 0.9 }));
  body.push(arrowHead(584, 222, 1, 0));
  body.push(`<path class="dia-edge dash" d="M 584 252 H 136"/>`);
  body.push(pathPulse('M 584 252 H 136', { dur: 1.4, delay: 1.3 }));
  body.push(arrowHead(136, 252, -1, 0));
  body.push(cap(360, 268, 'AllocateResponse：env / device nodes / mounts / annotations / CDI 名（§6）', { size: 9, anchor: 'middle' }));

  // node status → scheduler
  const st = node({ id: 'st', x: 36, y: 308, w: 280, h: 48, role: 'data', title: 'node status 更新', sub: 'capacity / allocatable（§5 资源账）', titleSize: 12, subSize: 8.5 });
  const sc = node({ id: 'sc', x: 484, y: 308, w: 200, h: 48, role: 'attn', title: 'kube-scheduler', sub: '过滤 → 打分（读 allocatable）', titleSize: 12, subSize: 8.5 });
  nodes.push(st, sc); body.push(st.svg, sc.svg);
  body.push(edge(kl, st, { nodes, portFrom: [136, 296], portTo: st.top, pulse: true, dur: 1.2, delay: 1.7, uid: UID, eid: 's' }));
  body.push(arrowHead(st.top[0], st.top[1], 0, 1));
  body.push(edge(st, sc, { nodes, pulse: true, dur: 1.4, delay: 2.1, uid: UID, eid: 'f' }));
  body.push(arrowHead(sc.left[0], sc.left[1], 1, 0));

  body.push(cap(36, 382, '可选接口：GetPreferredAllocation（优选子集，advisory 不保证）/ PreStartContainer（启动前钩子，注册期声明才调用）', { size: 9.5 }));
  body.push(cap(36, 400, 'kubelet 重启删除全部 Unix socket → plugin 须监测删除事件并重新注册，否则节点 GPU 计数归零', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 416, body, { label: 'device plugin 分配流程：plugin 向 kubelet 注册 socket 与资源名，ListAndWatch 长连接推送设备列表与健康变化，容器创建时 Allocate 返回注入指令，node status 更新后 scheduler 过滤打分' }).svg();
}

/* ============================================================
 * 1.1 §6（block 1）— Allocate 注入两路：envvar vs cdi-cri
 * ============================================================ */
function cdiInjectPaths() {
  const UID = 'c1b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Allocate 注入两路对照：envvar（OCI hook）vs cdi-cri（CRI CDIDevices）—— deviceListStrategy 四策略选路', { size: 12, color: 'var(--ink-soft)' }));

  const ar = node({ id: 'ar', x: 36, y: 128, w: 170, h: 56, role: 'data', title: 'AllocateResponse', sub: '逐容器注入指令（五类字段）', titleSize: 11.5, subSize: 8 });
  nodes.push(ar); body.push(ar.svg);

  // envvar 路
  body.push(zone({ x: 250, y: 44, w: 434, h: 96, label: 'envvar 路（默认）—— 需 NVIDIA Container Runtime' }));
  const ev = node({ id: 'ev', x: 266, y: 72, w: 180, h: 48, role: 'proj', title: 'NVIDIA_VISIBLE_DEVICES', sub: '= GPU-<uuid>', mono: true, titleSize: 9.5, subSize: 8.5 });
  const hk = node({ id: 'hk', x: 486, y: 72, w: 180, h: 48, role: 'op', title: 'nvidia-container-runtime', sub: 'OCI hook 读 env → 挂设备/驱动库', titleSize: 9.5, subSize: 7.5 });
  nodes.push(ev, hk); body.push(ev.svg, hk.svg);
  body.push(edge(ev, hk, { nodes, pulse: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'e' }));
  body.push(arrowHead(hk.left[0], hk.left[1], 1, 0));

  // cdi-cri 路
  body.push(zone({ x: 250, y: 156, w: 434, h: 110, label: 'cdi-cri 路 —— CDI-enabled 引擎（不需 NVIDIA runtime）' }));
  const cr = node({ id: 'cr', x: 266, y: 186, w: 180, h: 48, role: 'proj', title: 'CRI CDIDevices 字段', sub: '[nvidia.com/gpu=0]', mono: true, titleSize: 10.5, subSize: 8.5 });
  const en = node({ id: 'en', x: 486, y: 186, w: 180, h: 48, role: 'op', title: 'containerd / CRI-O', sub: '读 /etc/cdi/nvidia.json', titleSize: 10.5, subSize: 8.5 });
  nodes.push(cr, en); body.push(cr.svg, en.svg);
  body.push(edge(cr, en, { nodes, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'c' }));
  body.push(arrowHead(en.left[0], en.left[1], 1, 0));
  // 机制注记移左列空白区（原 y254 横排被 en→ct 贝塞尔在 ≈(529,255) 穿字，QUALITY redraw 1）
  body.push(cap(36, 246, 'kubelet 经 CRI 转发 CDIDevices', { size: 8.5 }));
  body.push(cap(36, 260, 'runtime 按 containerEdits 编辑 OCI spec', { size: 8.5 }));

  body.push(edge(ar, ev, { nodes, portFrom: ar.right, portTo: ev.left, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'a1' }));
  body.push(arrowHead(ev.left[0], ev.left[1], 1, 0));
  body.push(edge(ar, cr, { nodes, portFrom: ar.right, portTo: cr.left, pulse: true, dur: 1.3, delay: 0.4, uid: UID, eid: 'a2' }));
  body.push(arrowHead(cr.left[0], cr.left[1], 1, 0));

  // 两路汇到容器
  const ct = node({ id: 'ct', x: 280, y: 296, w: 160, h: 44, role: 'attn', title: '容器', sub: '设备节点 + 驱动库就绪', titleSize: 12, subSize: 8.5 });
  nodes.push(ct); body.push(ct.svg);
  // legacy 路绕右缘下行（避免穿过 cdi-cri 分区与 containerd 卡）
  const legacyOut = 'M 666 96 H 700 V 318 H 440';
  body.push(`<path class="dia-edge" d="${legacyOut}"/>`);
  body.push(pathPulse(legacyOut, { dur: 1.6, delay: 1.5 }));
  body.push(arrowHead(440, 318, -1, 0));
  body.push(edge(en, ct, { nodes, portFrom: en.bottom, portTo: ct.top, pulse: true, dur: 1.3, delay: 1.9, uid: UID, eid: 'n' }));
  body.push(arrowHead(ct.top[0], ct.top[1], 0, 1));
  body.push(cap(452, 282, 'envvar 路容器更新丢设备 → 切 CDI 路由 runtime 重放', { size: 8.5 }));

  body.push(cap(36, 362, 'containerEdits schema 七项：env / deviceNodes / mounts / hooks / intelRdt / additionalGIDs / netDevices（SPEC.md@v1.1.2）', { mono: true, size: 9.5 }));
  body.push(cap(36, 380, 'prose L223 四类列举滞后；annotations 是 spec 顶层/设备级字段，不属于 containerEdits；不存在的 kind 须报错', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 398, 'CDI 三前提：containerd ≥1.7 / CRI-O ≥1.24 · nvidia runtime 不得为 default · RuntimeClass 显式选择（gate GA 1.31，两侧启用）', { size: 9.5 }));

  return scene(720, 414, body, { label: 'CDI 注入两路：AllocateResponse 经 envvar 路 NVIDIA_VISIBLE_DEVICES 由 OCI hook 注入，或经 cdi-cri 路 CRI CDIDevices 由 containerd 读 vendor JSON 施加 containerEdits 七项编辑，两路汇入容器' }).svg();
}

/* ============================================================
 * 1.1 §5（afterHeading）— 节点 GPU 资源账：allocatable = 健康通告设备数
 * ============================================================ */
function gpuResourceAccount() {
  const UID = 'c1c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '节点 GPU 资源账：allocatable = 健康通告设备数 —— capacity 静态不变，GPU 没有系统预留减项（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  const cg = node({ id: 'cg', x: 36, y: 52, w: 200, h: 48, role: 'data', title: 'C_gpu = 8', sub: 'capacity：通告设备数（静态）', mono: true, titleSize: 13, subSize: 8.5 });
  const ub = node({ id: 'ub', x: 36, y: 116, w: 200, h: 48, role: 'attn', title: 'U_bad = 2', sub: 'unhealthy：ListAndWatch 推送', mono: true, titleSize: 13, subSize: 8.5 });
  const ag = node({ id: 'ag', x: 336, y: 84, w: 180, h: 56, role: 'norm', title: 'A_gpu = 8 − 2 = 6', sub: 'allocatable（式 1）', mono: true, titleSize: 13, subSize: 8.5 });
  nodes.push(cg, ub, ag); body.push(cg.svg, ub.svg, ag.svg);
  body.push(edge(cg, ag, { nodes, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 'c' }));
  body.push(arrowHead(ag.left[0], ag.left[1], 1, 0));
  body.push(edge(ub, ag, { nodes, pulse: true, strong: true, dur: 1.3, delay: 0.35, uid: UID, eid: 'u' }));
  body.push(arrowHead(ag.left[0], ag.left[1], 1, 0));
  body.push(cap(280, 76, '−', { size: 14, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(556, 72, 'CPU 对照（96 core）：', { size: 9 }));
  body.push(cap(556, 88, '94 = 96 − 1 − 1', { mono: true, size: 9.5 }));
  body.push(cap(556, 104, '减项 = 系统预留', { size: 9 }));
  body.push(cap(556, 120, 'GPU 无预留项', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(556, 140, 'kubectl describe node：', { size: 8.5 }));
  body.push(cap(556, 154, 'Capacity 8 / Allocatable 6', { mono: true, size: 8.5 }));

  // 两条账条
  body.push(bars({ x: 36, y: 180, h: 18, unit: 36, segs: [{ w: 6, tone: 'soft' }, { w: 2, tone: 'seal' }] }));
  body.push(cap(144, 174, '健康 6（可调度）', { size: 9, anchor: 'middle' }));
  body.push(cap(291, 174, '坏 2', { size: 9, anchor: 'middle' }));
  body.push(cap(36, 216, 'GPU：两数不相等是正常状态，不是配置错误', { size: 8.5 }));
  body.push(bars({ x: 392, y: 180, h: 18, unit: 3.2, segs: [{ w: 94, tone: 'soft' }, { w: 1, tone: 'warm' }, { w: 1, tone: 'warm' }] }));
  body.push(cap(542, 174, '94 可调度', { size: 9, anchor: 'middle' }));
  body.push(cap(392, 216, 'CPU：kube-reserved 1 + system-reserved 1（教学假设）', { size: 8.5 }));

  // 调度拟合
  const fit = node({ id: 'fit', x: 36, y: 236, w: 230, h: 48, role: 'op', title: 'Σ g_req ≤ A_gpu = 6', sub: '调度拟合（式 2，仅计 GPU 账）', mono: true, titleSize: 12, subSize: 8.5 });
  const pods = node({ id: 'pods', x: 306, y: 236, w: 190, h: 48, role: 'attn', title: '3-GPU Pod × 2', sub: '⌊6/3⌋ = 2 · 余量 0', mono: true, titleSize: 12, subSize: 8.5 });
  const pend = node({ id: 'pend', x: 536, y: 236, w: 148, h: 48, role: 'plain', title: '第 3 个 Pending', sub: '资源不满足（docs 逐字）', titleSize: 11, subSize: 7.5 });
  nodes.push(fit, pods, pend); body.push(fit.svg, pods.svg, pend.svg);
  body.push(edge(fit, pods, { nodes, pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: 'p' }));
  body.push(arrowHead(pods.left[0], pods.left[1], 1, 0));
  body.push(edge(pods, pend, { nodes, dash: true, pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'q' }));
  body.push(arrowHead(pend.left[0], pend.left[1], 1, 0));

  body.push(cap(36, 316, 'fleet 账（式 3）：4 节点 × 8 卡 = n_GPU 32 → A_fleet = 32 − 2 = 30 —— 容量规划 / goodput 用 30 而非 32', { mono: true, size: 10 }));
  body.push(cap(36, 336, 'unhealthy 不驱逐已分配 Pod（docs 逐字）—— allocatable 扣减只挡新 Pod；存量迁移靠 3.4 cordon/drain 故障编排', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 356, body, { label: 'GPU 资源账：capacity 8 减 unhealthy 2 得 allocatable 6，CPU 对照 96 减 2 预留得 94；调度拟合 3 卡 Pod 落 2 个余 0，第 3 个 Pending；fleet 32 减 2 得 30' }).svg();
}

/* ============================================================
 * 1.2 §7（block 0）— 三策略设备视图：MIG / time-slicing / MPS
 * ============================================================ */
function sharingDeviceViews() {
  const UID = 'c1d';
  const body = [];

  body.push(cap(36, 24, '同一张 H100（132 SM / 80 GB）三种平台策略的设备视图 —— 隔离强度与统计复用收益反向', { size: 12, color: 'var(--ink-soft)' }));

  // MIG single 面板：7 GI + 第 8 memory slice 空闲
  body.push(zone({ x: 36, y: 48, w: 212, h: 210, label: 'MIG single · 7×1g.10gb' }));
  for (let k = 0; k < 7; k++) {
    const r = k < 4 ? 0 : 1, c = k < 4 ? k : k - 4;
    const x = 52 + c * 45, y = 78 + r * 46;
    body.push(`<g class="dia-node dia-node-cache"><rect x="${x}" y="${y}" width="40" height="40" rx="6"/></g>`);
    body.push(cap(x + 20, y + 16, `GI${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 20, y + 31, '10 GB', { mono: true, size: 7.5, anchor: 'middle' }));
  }
  body.push(`<rect class="dia-mx-off" x="187" y="124" width="40" height="40" rx="6"/>`);
  body.push(cap(207, 140, '空闲', { size: 7.5, anchor: 'middle' }));
  body.push(cap(207, 155, '10 GB', { mono: true, size: 7.5, anchor: 'middle' }));
  body.push(cap(52, 192, '每 GI 1/7 SM · 硬件物理分区', { size: 8.5 }));
  body.push(cap(52, 208, 'SM/显存/带宽/错误四重隔离', { size: 8.5 }));
  body.push(cap(52, 228, '搁浅 24 GB/卡 = 30%', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 242, '（7×2 GB 圆整 + 第 8 slice 空闲）', { size: 7.5 }));

  // time-slicing 面板：10 replica 时间交错
  body.push(zone({ x: 262, y: 48, w: 212, h: 210, label: 'time-slicing · replicas=10' }));
  body.push(`<g class="dia-node dia-node-data"><rect x="278" y="78" width="180" height="84" rx="8"/></g>`);
  for (let k = 0; k < 10; k++) {
    const r = k < 5 ? 0 : 1, c = k < 5 ? k : k - 5;
    const x = 286 + c * 34, y = 88 + r * 24;
    // sig-cell 依次亮起 = 时间轴交错执行（--i ≤ 1.35，3.5s 截图时刻全亮）
    body.push(`<g class="dia-node dia-node-attn sig-cell" style="--i:${(k * 0.15).toFixed(2)}"><rect x="${x}" y="${y}" width="30" height="18" rx="4"/>` +
      `<text class="dia-sub dia-mono" x="${x + 15}" y="${y + 13}" text-anchor="middle" font-size="7.5">r${k}</text></g>`);
  }
  body.push(cap(368, 154, '同一算力时间轴交错执行', { size: 8.5, anchor: 'middle' }));
  body.push(cap(278, 192, '零隔离：全显存可见（80 GB）', { size: 8.5 }));
  body.push(cap(278, 208, '同一 fault domain（GPU 级错误共担）', { size: 8 }));
  body.push(cap(278, 228, '统计复用：u_GPU 0.08 → 0.80', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(278, 242, '公平分按进程非按 replica', { size: 7.5 }));

  // MPS 面板：4 client 空间并发 + 配额
  body.push(zone({ x: 488, y: 48, w: 212, h: 210, label: 'MPS · replicas=4（实验性）' }));
  body.push(`<g class="dia-node dia-node-data"><rect x="504" y="78" width="180" height="84" rx="8"/></g>`);
  for (let k = 0; k < 4; k++) {
    const r = k < 2 ? 0 : 1, c = k % 2;
    const x = 510 + c * 90, y = 84 + r * 40;
    body.push(`<g class="dia-node dia-node-norm"><rect x="${x}" y="${y}" width="84" height="34" rx="6"/></g>`);
    body.push(cap(x + 42, y + 14, `client${k}`, { mono: true, size: 8.5, anchor: 'middle' }));
    body.push(cap(x + 42, y + 28, '20 GB · 25%', { mono: true, size: 7.5, anchor: 'middle' }));
  }
  body.push(cap(594, 176, '空间并发 · 配额强制', { size: 8.5, anchor: 'middle' }));
  body.push(cap(504, 192, '内存保护有 · 带宽 QoS 无', { size: 8.5 }));
  body.push(cap(504, 208, '错误隔离无（致命错误可波及）', { size: 8 }));
  body.push(cap(504, 228, '与 TS 互斥 · MIG 卡不支持', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(504, 242, 'v0.15.0 起实验性 · 仅全 GPU', { size: 7.5 }));

  body.push(cap(36, 286, '设备视图 = advertise 层：MIG single 通告 56（8×7）· TS 通告 80（8×10）· MPS 通告 32（8×4）—— 物理算力不变', { mono: true, size: 9.5 }));
  body.push(cap(36, 304, 'MPS 配额：80/4 = 20 GB/client · 算力 25%；TS 显存项是需求预算非隔离保证（式 5：min(12,10) = 10）', { size: 9.5 }));
  body.push(cap(36, 322, '选型：不可信多租户/延迟 SLO → MIG；可信轻载 → TS；需显存硬上限且无 MIG → MPS/HAMi（§7 三规则）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 340, body, { label: '三种共享策略设备视图：MIG single 七个 GI 各 10 GB 四重隔离但搁浅 24 GB，time-slicing 十个 replica 时间交错零隔离统计复用到 0.80，MPS 四 client 空间并发配额 20 GB 与 25% 无错误隔离' }).svg();
}

/* ============================================================
 * 1.2 §7（afterHeading）— 隔离-利用率权衡账：四配置逐格算
 * ============================================================ */
function isolationUtilization() {
  const UID = 'c1e';
  const body = [];

  body.push(cap(36, 24, '隔离-利用率权衡账：脊负载 8 GB 常驻 · u_GPU,i = 0.08 占空比 —— 四配置逐格算（教学假设）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(196, 64, '密度（replica/节点）', { size: 9.5 }));
  body.push(cap(420, 64, '物理利用率 u_GPU', { size: 9.5 }));
  body.push(cap(608, 64, '隔离 SM/显存/带宽/错误', { size: 8 }));

  const rows = [
    ['独占全卡（none）', 8, '8（1×）', 0.08, '0.08', '全/全/全/全', '8×8 = 64/640 GB = 10%', 'soft'],
    ['MIG single 7×1g', 56, '56（7×）', 0.08, '0.08', '有/有/有/有', 'SM 侧仍 0.08（占空比保持）· 搁浅 24 GB/卡', 'warm'],
    ['time-slicing r=10', 80, '80（10×）', 0.80, '0.80', '无/无/无/无', 'Σu_GPU = 0.8 ≤ 1 无争用（命题 2）· 显存无强制', 'seal'],
    ['MPS r=4', 32, '32（4×）', 0.32, '0.32', '逻辑/有/无/无', '上限 20 GB · 25% 强制 · 无错误隔离', 'soft'],
  ];
  rows.forEach(([name, dens, dlab, u, ulab, iso, note, tone], i) => {
    const y = 84 + i * 52;
    body.push(cap(36, y + 14, name, { size: 10.5, weight: '650' }));
    body.push(`<rect class="dia-bar dia-bar-soft" x="196" y="${y + 2}" width="${dens * 2.0}" height="14" rx="3"/>`);
    body.push(cap(196 + dens * 2.0 + 8, y + 14, dlab, { mono: true, size: 9 }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.4).toFixed(1)}" x="420" y="${y + 2}" width="${Math.max(3, u * 160)}" height="14" rx="3"/>`);
    body.push(cap(420 + Math.max(3, u * 160) + 8, y + 14, ulab, { mono: true, size: 9 }));
    body.push(cap(608, y + 14, iso, { mono: true, size: 8.5 }));
    body.push(cap(196, y + 32, note, { size: 8.5 }));
  });

  // MIG 显存搁浅账
  body.push(cap(36, 310, 'MIG 显存账/卡：', { size: 9.5 }));
  body.push(bars({ x: 196, y: 296, h: 18, unit: 3.6, segs: [{ w: 56, tone: 'soft' }, { w: 24, tone: 'seal' }] }));
  body.push(cap(296, 290, '7×8 = 56 GB 用（70%）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(447, 290, '搁浅 24（30%）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(196, 332, '7×2 GB profile 圆整 + 10 GB 第 8 slice 空闲；节点级 448/640 = 70%，192 GB 不可用', { size: 8.5 }));

  body.push(cap(36, 358, '① 不可信多租户 / 延迟 SLO 敏感 → MIG：带宽 QoS 与错误隔离是硬需求，30% 显存搁浅是隔离的价格', { size: 9.5 }));
  body.push(cap(36, 376, '② 可信批处理 / 开发机 / 突发轻载 → TS：replicas = min(⌊1/u_GPU⌋, ⌊Mem_gpu/Mem_req⌋) = min(12,10) = 10', { size: 9.5 }));
  body.push(cap(36, 394, '③ 可信进程 · 需显存硬上限 · 卡无 MIG → MPS（实验性自担风险）/ HAMi（软件配额）；要错误隔离回 MIG 或整卡', { size: 9.5 }));

  return scene(720, 410, body, { label: '隔离利用率权衡：独占密度 8 利用率 0.08，MIG 密度 56 利用率 0.08 四重隔离搁浅 30% 显存，time-slicing 密度 80 利用率 0.80 零隔离，MPS 密度 32 利用率 0.32 配额强制；选型三规则' }).svg();
}

/* ============================================================
 * 1.3 §2（block 0）— DRA 结构化分配六步：四 kinds + claim.status.allocation
 * ============================================================ */
function draAllocationFlow() {
  const UID = 'c1f';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'DRA 结构化分配六步：分配结果写 claim.status.allocation（scheduler），不是 kubelet 本地 Allocate 响应', { size: 12, color: 'var(--ink-soft)' }));

  const dr = node({ id: 'dr', x: 36, y: 48, w: 180, h: 52, role: 'proj', title: 'DRA driver', sub: 'DaemonSet · v0.5.1', titleSize: 12, subSize: 8.5 });
  const rc = node({ id: 'rc', x: 252, y: 48, w: 200, h: 52, role: 'op', title: 'resourceclaim-controller', sub: 'template → claim', titleSize: 10, subSize: 8.5 });
  const ks = node({ id: 'ks', x: 488, y: 48, w: 196, h: 52, role: 'attn', title: 'kube-scheduler', sub: 'CEL 过滤 + 分配', titleSize: 12, subSize: 8.5 });
  nodes.push(dr, rc, ks); body.push(dr.svg, rc.svg, ks.svg);

  const api = node({ id: 'api', x: 36, y: 150, w: 648, h: 52, role: 'data', title: 'apiserver', sub: 'ResourceSlice / ResourceClaim / DeviceClass / ResourceClaimTemplate', titleSize: 12.5, subSize: 9 });
  nodes.push(api); body.push(api.svg);

  body.push(edge(dr, api, { nodes, portFrom: dr.bottom, portTo: [126, 150], pulse: true, dur: 1.1, delay: 0, uid: UID, eid: '1' }));
  body.push(arrowHead(126, 150, 0, 1));
  body.push(cap(140, 130, '① 发布 ResourceSlice（设备池/属性/容量）', { size: 8.5 }));
  body.push(edge(rc, api, { nodes, portFrom: rc.bottom, portTo: [352, 150], pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: '2' }));
  body.push(arrowHead(352, 150, 0, 1));
  body.push(cap(366, 130, '② template → claim（per-Pod 生成）', { size: 8.5 }));
  body.push(edge(ks, api, { nodes, portFrom: ks.bottom, portTo: [586, 150], pulse: true, dur: 1.1, delay: 0.8, uid: UID, eid: '3' }));
  body.push(arrowHead(586, 150, 0, 1));
  body.push(cap(600, 130, '③ CEL 过滤 slice', { size: 8.5 }));
  body.push(cap(684, 220, '④ 分配，写 claim.status.allocation', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));

  const kube = node({ id: 'kube', x: 36, y: 252, w: 648, h: 56, role: 'norm', title: 'kubelet ⇄ driver gRPC', sub: '⑥ NodePrepareResources → CDI 注入设备节点/挂载 → 容器启动；删除时 NodeUnprepareResources 释放', titleSize: 12.5, subSize: 9 });
  nodes.push(kube); body.push(kube.svg);
  body.push(edge(api, kube, { nodes, portFrom: [360, 202], portTo: kube.top, pulse: true, dur: 1.2, delay: 1.3, uid: UID, eid: '5' }));
  body.push(arrowHead(kube.top[0], kube.top[1], 0, 1));
  body.push(cap(374, 232, '⑤ Pod bind（spec.nodeName）', { size: 8.5 }));

  // 四 kinds 分工
  body.push(cap(36, 330, '四 kinds 分工（resource.k8s.io/v1 · GA 1.34、v1.35 gate 锁死；GA ≠ 全部子特性 GA）', { size: 9.5 }));
  const kinds = [
    ['k0', 'DeviceClass', 'cluster-scoped · admin/driver', 'proj'],
    ['k1', 'ResourceSlice', 'driver 发布节点设备池', 'data'],
    ['k2', 'ResourceClaim', 'workload 请求 · 可共享引用', 'attn'],
    ['k3', 'ResourceClaimTemplate', 'per-Pod 自动生成 claim', 'norm'],
  ];
  kinds.forEach(([id, title, sub, role], i) => {
    const n = node({ id, x: 36 + i * 162, y: 340, w: 150, h: 48, role, title, sub, mono: true, titleSize: 9.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(cap(36, 412, 'CEL first-fit + pool/slice 名字典序；限额：每 slice ≤64 设备 · 每设备属性值 ≤48 · derived ≤32/request', { mono: true, size: 9.5 }));
  body.push(cap(36, 430, 'DRA 无抢占（高优只能 pending 等设备释放）；pre-scheduled Pod（直写 nodeName）绕过分配 —— claim 无人写 status.allocation', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 446, body, { label: 'DRA 分配六步：driver 发布 ResourceSlice，controller 由模板生成 claim，scheduler CEL 过滤并写 claim.status.allocation，Pod bind 后 kubelet 经 NodePrepareResources CDI 注入设备；四 kinds 分工' }).svg();
}

/* ============================================================
 * 1.3 §6（block 1）— IMEX ComputeDomain 五步链（GB200 NVL72）
 * ============================================================ */
function imexComputeDomainChain() {
  const UID = 'c1g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'IMEX ComputeDomain 五步链：72-GPU NVLink 域「域内可达 + 域外隔离」的 CR 编排（GB200 NVL72）', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', 48, 'ComputeDomain CR', 'resource.nvidia.com/v1beta1 · spec immutable', 'proj'],
    ['s1', 118, 'per-domain DaemonSet', '每节点一个 nvidia-imex daemon pod', 'op'],
    ['s2', 188, 'ComputeDomainClique CR', 'driver namespace · daemon 发布 IP/clique/readiness', 'data'],
    ['s3', 258, 'workload Pod claim channel', 'DeviceClass: compute-domain-default-channel.nvidia.com', 'attn'],
    ['s4', 328, '容器注入', '/dev/nvidia-caps-imex-channels/chan* + /imexd socket', 'norm'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 340, h: 44, role, title, sub, mono: true, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  const notes = [
    'compute-domain-controller watch',
    'daemon 发布 IP / clique 成员 / readiness',
    'controller 建 per-channel ResourceClaimTemplate',
    'compute-domain-kubelet-plugin NodePrepareResources',
  ];
  for (let i = 0; i < 4; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].bottom, portTo: steps[i + 1].top, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(steps[i + 1].top[0], steps[i + 1].top[1], 0, 1));
    body.push(cap(392, 105 + i * 70, notes[i], { size: 8.5 }));
  }
  body.push(cap(392, 352, '域内 MNNVL 可达 + 域外隔离', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(392, 368, '（ephemeral · 生命周期随 workload）', { size: 8.5 }));
  body.push(cap(392, 388, 'CUDA 跨节点显存 export/import', { size: 8.5 }));

  body.push(cap(36, 408, 'CR API group resource.nvidia.com ≠ DRA driver 名 compute-domain.nvidia.com（channel device.driver）≠ gpu.nvidia.com（GPU）', { mono: true, size: 9 }));
  body.push(cap(36, 426, 'numNodes=0 默认不等齐域成员 —— 域完整性归 gang（2.1）/ rendezvous（3.2）；裸机 channel mknod 重启不持久', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 442, body, { label: 'IMEX 五步链：ComputeDomain CR 经 controller 建 per-domain DaemonSet，daemon 发布成员成 Clique CR，controller 建 channel claim 模板，workload claim 后经 kubelet plugin 注入 imex channel 设备，域内 MNNVL 可达域外隔离' }).svg();
}

/* ============================================================
 * 1.3 §4（afterHeading）— NUMA 对齐准入不变式：min 账 + R_slow
 * ============================================================ */
function numaAdmissionAccount() {
  const UID = 'c1h';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'NUMA 对齐准入不变式：BW_H2D = min(64, 40) = 40 GB/s —— single-numa-node 把错配压成 0-1 决策', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 52, w: 300, h: 120, label: 'NUMA node 0（socket 0）' }));
  body.push(zone({ x: 384, y: 52, w: 300, h: 120, label: 'NUMA node 1（socket 1）' }));
  const d0 = node({ id: 'd0', x: 52, y: 84, w: 120, h: 40, role: 'cache', title: 'host DRAM', sub: 'buffer 本地', titleSize: 10.5, subSize: 8 });
  const g0 = node({ id: 'g0', x: 200, y: 84, w: 120, h: 40, role: 'attn', title: 'GPU（x16）', sub: 'PCIe Gen5 64 GB/s', titleSize: 10.5, subSize: 7.5 });
  const g1 = node({ id: 'g1', x: 400, y: 84, w: 120, h: 40, role: 'attn', title: 'GPU（x16）', sub: '64 GB/s', titleSize: 10.5, subSize: 7.5 });
  const d1 = node({ id: 'd1', x: 548, y: 84, w: 120, h: 40, role: 'cache', title: 'host DRAM', sub: 'buffer 错配在此', titleSize: 10.5, subSize: 8 });
  nodes.push(d0, g0, g1, d1); body.push(d0.svg, g0.svg, g1.svg, d1.svg);
  body.push(edge(d0, g0, { nodes, pulse: true, strong: true, dur: 1.2, delay: 0, uid: UID, eid: 'l' }));
  body.push(arrowHead(g0.left[0], g0.left[1], 1, 0));
  body.push(cap(186, 98, '64', { mono: true, size: 8, anchor: 'middle' }));
  const cross = 'M 608 124 V 152 H 260 V 124';
  body.push(`<path class="dia-edge strong" d="${cross}"/>`);
  body.push(pathPulse(cross, { dur: 2.2, delay: 0.6 }));
  body.push(arrowHead(260, 124, 0, -1));
  body.push(cap(434, 148, '跨 socket：多一跳 inter-socket link → min(64, 40) = 40 GB/s', { size: 8.5, anchor: 'middle' }));
  body.push(cap(360, 190, 'inter-socket 有效 40 GB/s（教学假设，recap gpu 7.2）—— 只剩本地的 62.5%', { size: 8.5, anchor: 'middle' }));

  const r = node({ id: 'r', x: 36, y: 216, w: 200, h: 52, role: 'data', title: 'r_H2D = 40/64 = 0.625', sub: '跨/本地有效带宽比', mono: true, titleSize: 11.5, subSize: 8.5 });
  const rs = node({ id: 'rs', x: 280, y: 216, w: 230, h: 52, role: 'attn', title: 'R_slow(f) = 1 + 0.6f', sub: '式 (2)：全错配后总时间比', mono: true, titleSize: 12.5, subSize: 8.5 });
  nodes.push(r, rs); body.push(r.svg, rs.svg);
  body.push(edge(r, rs, { nodes, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: 's' }));
  body.push(arrowHead(rs.left[0], rs.left[1], 1, 0));
  body.push(cap(540, 234, 'f = 0.25 → 1.15（慢 15%）', { mono: true, size: 9.5 }));
  body.push(cap(540, 252, 'f = 0.5 → 1.3（慢 30%）', { mono: true, size: 9.5 }));

  body.push(cap(36, 294, '单笔账：传 10 GB 本地 0.15625 s vs 跨 socket 0.25 s —— 多 93.75 ms（字节数不变，时间 = 字节 ÷ 带宽）', { mono: true, size: 9.5 }));

  body.push(cap(36, 318, 'Topology Manager（stable 1.27）policy 四档 —— CPU/Device/Memory Manager hint 取交集对齐：', { size: 9.5 }));
  const pol = [
    ['p0', 'none', '不对齐（默认）', 'plain'],
    ['p1', 'best-effort', '尽力 · 仍准入', 'plain'],
    ['p2', 'restricted', '必须对齐 · 否则拒', 'op'],
    ['p3', 'single-numa-node', '全落单 NUMA · 否则拒', 'attn'],
  ];
  pol.forEach(([id, title, sub, role], i) => {
    const n = node({ id, x: 36 + i * 168, y: 328, w: 156, h: 44, role, title, sub, mono: true, titleSize: 10, subSize: 8 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(cap(36, 396, 'admission failure 不重调度（已 bind 成功，失败在 kubelet 准入）—— 靠控制环重建 Pod；best-effort 错配是概率事件，监控难归因', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 412, body, { label: 'NUMA 准入账：本地 H2D 走 PCIe 64 GB/s，buffer 错配到另一 socket 多一跳取 min 得 40；R_slow 等于 1 加 0.6f，f 0.25 慢 15%；Topology Manager 四档 policy 把错配压成准入 0-1 决策' }).svg();
}

/* ============================================================
 * 1.4 §2（block 0）— 运行时栈两代注入 + 启动路径串行账
 * ============================================================ */
function runtimeStackBoot() {
  const UID = 'c1i';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '容器运行时栈两代注入 + 启动路径串行账 —— 热节点的杠杆在镜像不在注入（时长为教学假设）', { size: 12, color: 'var(--ink-soft)' }));

  const kl = node({ id: 'kl', x: 36, y: 48, w: 220, h: 36, role: 'op', title: 'kubelet', titleSize: 12 });
  const cd = node({ id: 'cd', x: 36, y: 112, w: 220, h: 44, role: 'proj', title: 'containerd / CRI-O', sub: 'OCI spec 生成/应用环节', titleSize: 11.5, subSize: 8 });
  const ru = node({ id: 'ru', x: 36, y: 208, w: 220, h: 44, role: 'norm', title: 'runc → 容器进程', sub: 'CUDA init：设备节点 + 驱动库', titleSize: 11.5, subSize: 8 });
  nodes.push(kl, cd, ru); body.push(kl.svg, cd.svg, ru.svg);
  body.push(edge(kl, cd, { nodes, portFrom: kl.bottom, portTo: cd.top, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'k' }));
  body.push(arrowHead(cd.top[0], cd.top[1], 0, 1));
  body.push(cap(158, 102, 'CRI（gRPC）', { size: 8.5 }));
  body.push(edge(cd, ru, { nodes, portFrom: cd.bottom, portTo: ru.top, pulse: true, dur: 1.1, delay: 1.4, uid: UID, eid: 'r' }));
  body.push(arrowHead(ru.top[0], ru.top[1], 0, 1));
  body.push(cap(158, 186, 'OCI runtime spec', { size: 8.5 }));

  body.push(zone({ x: 300, y: 48, w: 384, h: 150, label: '两代注入（GPU 注入发生在 OCI spec 环节）' }));
  const lg = node({ id: 'lg', x: 316, y: 76, w: 352, h: 44, role: 'data', title: 'legacy：nvidia-container-runtime（OCI prestart hook）', sub: 'NVIDIA_VISIBLE_DEVICES envvar → libnvidia-container → 挂设备/驱动库', titleSize: 10, subSize: 8 });
  const cdi = node({ id: 'cdi', x: 316, y: 132, w: 352, h: 44, role: 'attn', title: 'CDI：runtime 读 /etc/cdi/ vendor JSON', sub: 'containerEdits 施加 OCI spec（schema 七项）· DRA 强制 CDI', titleSize: 10.5, subSize: 8 });
  nodes.push(lg, cdi); body.push(lg.svg, cdi.svg);
  body.push(edge(cd, lg, { nodes, portFrom: cd.right, portTo: lg.left, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'l' }));
  body.push(arrowHead(lg.left[0], lg.left[1], 1, 0));
  body.push(edge(cd, cdi, { nodes, portFrom: cd.right, portTo: cdi.left, pulse: true, dur: 1.2, delay: 0.7, uid: UID, eid: 'c' }));
  body.push(arrowHead(cdi.left[0], cdi.left[1], 1, 0));
  const out = 'M 600 198 V 230 H 256';
  body.push(`<path class="dia-edge strong" d="${out}"/>`);
  body.push(pathPulse(out, { dur: 1.6, delay: 1.0 }));
  body.push(arrowHead(256, 230, -1, 0));
  body.push(cap(430, 224, 'OCI spec（edits 已施加）', { size: 8.5, anchor: 'middle' }));

  // 启动路径账
  body.push(cap(36, 268, '启动路径串行分解（命题 1）：相邻段数据依赖，不可重叠 —— 总时间 = 各段之和', { size: 9.5 }));
  body.push(cap(36, 284, '热节点 t_boot = 0.2 + 20 + 0.05 + 0.3 + 0.5 = 21.05 s', { mono: true, size: 9.5 }));
  body.push(bars({ x: 36, y: 290, h: 18, unit: 26.6, segs: [{ w: 0.2, tone: 'soft' }, { w: 20, tone: 'seal' }, { w: 0.05, tone: 'soft' }, { w: 0.3, tone: 'warm' }, { w: 0.5, tone: 'ink' }] }));
  body.push(cap(310, 324, '镜像拉取 20 s ≈ 95.0% —— 杠杆在镜像（预热/模型加载归 5.1/5.2）；inject 仅 0.05 s 毫秒级 OCI 编辑', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 344, '冷节点 = 60（driver）+ 2（advertise）+ 21.05 = 83.05 s', { mono: true, size: 9.5 }));
  body.push(cap(435, 344, 'advertise 2 s', { size: 8.5, anchor: 'middle' }));
  body.push(bars({ x: 36, y: 350, h: 18, unit: 6.5, segs: [{ w: 60, tone: 'warm' }, { w: 2, tone: 'soft' }, { w: 21.05, tone: 'ink' }] }));
  body.push(cap(231, 384, 'driver 容器加载 + 内核模块初始化 60 s（仅冷节点）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(513, 384, '热路径 21.05 s', { size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 406, 'DRA 轨把 advertise 段换成 ResourceSlice 发布（串行结构相同）；版本门槛两档：containerd ≥1.7 CDI-capable / ≥2.0 默认启用', { size: 9.5 }));
  body.push(cap(36, 424, 'CDI 模式 nvidia runtime 不得为 default —— DCGM exporter 等 utility pod 同样经 RuntimeClass nvidia 显式选择', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 440, body, { label: '运行时栈：kubelet 经 CRI 到 containerd，legacy OCI hook 或 CDI vendor JSON 两代注入后经 runc 起容器；启动账热节点 21.05 秒镜像拉取占 95%，冷节点加驱动 60 秒与通告 2 秒得 83.05 秒' }).svg();
}

/* ============================================================
 * 1.4 §4（block 1）— 组件依赖 DAG：升级顺序 = 拓扑序（σ 见证）
 * ============================================================ */
function componentDependencyDag() {
  const UID = 'c1j';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '组件依赖 DAG：升级顺序 = 拓扑序（命题 2）—— 边 A→B = B 消费 A 的接口/输出', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 72, '14 组件一切容器化', { size: 9.5, weight: '650' }));
  body.push(cap(36, 88, '（含 driver）—— 标准 OS', { size: 8.5 }));
  body.push(cap(36, 104, '镜像 + 容器换组件', { size: 8.5 }));

  const dv = node({ id: 'dv', x: 36, y: 140, w: 150, h: 56, role: 'attn', title: 'NVIDIA driver', sub: '内核模块 + 用户态库', titleSize: 11.5, subSize: 8 });
  const tk = node({ id: 'tk', x: 250, y: 48, w: 160, h: 44, role: 'proj', title: 'container toolkit', sub: '消费驱动库 · 产 CDI spec', titleSize: 10.5, subSize: 7.5 });
  const dp = node({ id: 'dp', x: 250, y: 120, w: 160, h: 44, role: 'proj', title: 'device-plugin', sub: '消费 NVML/设备节点', titleSize: 10.5, subSize: 8 });
  const dc = node({ id: 'dc', x: 250, y: 192, w: 160, h: 44, role: 'cache', title: 'DCGM / nv-hostengine', sub: '消费驱动', titleSize: 9.5, subSize: 8 });
  const mg = node({ id: 'mg', x: 250, y: 264, w: 160, h: 44, role: 'op', title: 'MIG Manager', sub: 'mig-parted · 几何先于分配', titleSize: 10.5, subSize: 7.5 });
  const gf = node({ id: 'gf', x: 250, y: 336, w: 160, h: 44, role: 'norm', title: 'GFD', sub: '消费 NVML 产标签', titleSize: 11, subSize: 8 });
  const nf = node({ id: 'nf', x: 36, y: 336, w: 150, h: 44, role: 'plain', title: 'NFD', sub: '节点特征发现（不依赖 driver）', titleSize: 11, subSize: 7 });
  const va = node({ id: 'va', x: 470, y: 120, w: 170, h: 44, role: 'norm', title: 'validator', sub: '消费分配结果做验证', titleSize: 10.5, subSize: 8 });
  const ex = node({ id: 'ex', x: 470, y: 192, w: 170, h: 44, role: 'cache', title: 'dcgm-exporter', sub: '消费 DCGM field', titleSize: 10.5, subSize: 8 });
  const lb = node({ id: 'lb', x: 470, y: 336, w: 170, h: 44, role: 'plain', title: '节点标签', sub: 'gpu.* / clique → nodeSelector', titleSize: 10.5, subSize: 7.5 });
  nodes.push(dv, tk, dp, dc, mg, gf, nf, va, ex, lb);
  body.push(dv.svg, tk.svg, dp.svg, dc.svg, mg.svg, gf.svg, nf.svg, va.svg, ex.svg, lb.svg);

  // 九边（σ 逐边前向）
  const edges = [
    [dv, tk, 0], [dv, dp, 0.2], [dv, dc, 0.4], [dv, mg, 0.6], [dv, gf, 0.8],
    [tk, dp, 1.0, 'v'], [dp, va, 1.2], [dc, ex, 1.4], [nf, gf, 1.6], [gf, lb, 1.8],
  ];
  edges.forEach(([a, b, delay, vert], i) => {
    if (vert === 'v') {
      body.push(edge(a, b, { nodes, portFrom: a.bottom, portTo: b.top, pulse: true, dur: 1.0, delay, uid: UID, eid: `e${i}` }));
      body.push(arrowHead(b.top[0], b.top[1], 0, 1));
    } else {
      body.push(edge(a, b, { nodes, pulse: true, dur: 1.2, delay, uid: UID, eid: `e${i}` }));
      body.push(arrowHead(b.left[0], b.left[1], 1, 0));
    }
  });

  body.push(cap(36, 400, 'σ = (NFD, driver, toolkit, device-plugin, DCGM, MIG Manager, GFD, dcgm-exporter, validator) —— 九边全前向 ⇒ 无环', { mono: true, size: 9 }));
  body.push(cap(36, 418, '反例：device-plugin 先于 driver 升级 → NVML init 失败 → allocatable = 0，GPU Pod 全 pending；驱动重载须先 cordon/drain', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 434, body, { label: '组件依赖 DAG：driver 为根消费出 toolkit、device-plugin、DCGM、MIG Manager、GFD，toolkit 先于 device-plugin，DCGM 先于 exporter，NFD 先于 GFD，GFD 产节点标签；拓扑序见证 σ 九边全前向' }).svg();
}

/* ============================================================
 * 1.4 §3（afterHeading）— GPU Operator 双轨互斥：GPUCluster vs ClusterPolicy
 * ============================================================ */
function operatorDualTrack() {
  const UID = 'c1k';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'GPU Operator v26.7.3 双轨互斥：同一套节点软件栈的两种分配后端 —— 一集群只能选一个', { size: 12, color: 'var(--ink-soft)' }));
  body.push(`<text class="dia-cap sig-diag" style="--i:0;fill:var(--seal-deep)" x="360" y="44" text-anchor="middle" font-size="9.5" font-weight="650">互斥</text>`);

  body.push(zone({ x: 36, y: 52, w: 316, h: 200, label: 'ClusterPolicy（device-plugin 轨）' }));
  const cp = node({ id: 'cp', x: 52, y: 84, w: 284, h: 44, role: 'proj', title: 'k8s-device-plugin', sub: 'nvidia.com/gpu 整数计数（1.1）', titleSize: 11.5, subSize: 8.5 });
  nodes.push(cp); body.push(cp.svg);
  body.push(cap(52, 152, '区分性组件：toolkit / GFD / MIG Manager', { size: 8.5 }));
  body.push(cap(52, 168, 'sandbox device plugin / Kata / KubeVirt / vGPU', { size: 8.5 }));
  body.push(cap(52, 190, '拓扑：Topology Manager hint + 标签', { size: 8.5 }));
  body.push(cap(52, 206, '健康：ListAndWatch unhealthy 上报', { size: 8.5 }));
  body.push(cap(52, 228, 'MIG：Manager 预配置几何 · 无单例名约束', { size: 8.5 }));

  body.push(zone({ x: 368, y: 52, w: 316, h: 200, label: 'GPUCluster（DRA 轨）' }));
  const gc = node({ id: 'gc', x: 384, y: 84, w: 284, h: 44, role: 'attn', title: 'DRA driver（gpu/mig/vfio DeviceClass）', sub: '结构化分配 · ComputeDomain API 仅此轨', titleSize: 10, subSize: 8 });
  nodes.push(gc); body.push(gc.svg);
  body.push(cap(384, 152, '区分性组件：DRA driver + ComputeDomain', { size: 8.5 }));
  body.push(cap(384, 168, 'controller/kubelet plugin + DRA validator', { size: 8.5 }));
  body.push(cap(384, 190, 'DCGM Exporter 默认开 · standalone DCGM 默认关', { size: 8.5 }));
  body.push(cap(384, 206, '健康：NVMLDeviceHealthCheck alpha → device taint', { size: 8.5 }));
  body.push(cap(384, 228, 'cluster-scoped singleton · 名必须 gpu-cluster', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 276, '官方逐字："A cluster can have either a GPUCluster or a ClusterPolicy resource, but not both"', { mono: true, size: 9.5 }));
  const helm = node({ id: 'helm', x: 36, y: 296, w: 648, h: 44, role: 'op', title: 'helm upgrade --install gpu-operator nvidia/gpu-operator --version=v26.7.3', sub: '--set clusterPolicy.deployCR=false --set gpuCluster.deployCR=true', mono: true, titleSize: 10, subSize: 9 });
  nodes.push(helm); body.push(helm.svg);

  body.push(cap(36, 364, '迁移不是原地混跑：托管 gpu.nvidia.com DeviceClass 默认不设 extendedResourceName 桥（DRAExtendedResource GA 1.37）', { size: 9.5 }));
  body.push(cap(36, 382, 'helm uninstall 时 GPUCluster 因 resource policy 保留不删 —— 切轨/卸载前须显处理该 CR；驱动升级 = DaemonSet 滚动更新（§4）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 398, body, { label: 'GPU Operator 双轨互斥：ClusterPolicy 轨走 device-plugin 整数计数，GPUCluster 轨走 DRA 结构化分配且 ComputeDomain API 仅此轨、单例名必须 gpu-cluster；helm 两个 deployCR 键切换，uninstall 保留 GPUCluster' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    replacesBlock: 0,
    title: 'device plugin 分配流程：Registration / ListAndWatch / Allocate',
    svg: devicePluginFlow,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    replacesBlock: 1,
    title: 'Allocate 注入两路：envvar（OCI hook）vs cdi-cri（containerEdits 七项）',
    svg: cdiInjectPaths,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/01-device-plugin-resource-model',
    afterHeading: /^## 5\. /,
    title: '节点 GPU 资源账：allocatable = 8 − 2 = 6（GPU 无系统预留项）',
    svg: gpuResourceAccount,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    replacesBlock: 0,
    title: '三策略设备视图：MIG 四重隔离 / TS 零隔离 / MPS 配额强制',
    svg: sharingDeviceViews,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/02-gpu-sharing-partitioning-strategies',
    afterHeading: /^## 7\. /,
    title: '隔离-利用率权衡账：密度 8/56/80/32 × 利用率 0.08/0.08/0.80/0.32',
    svg: isolationUtilization,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    replacesBlock: 0,
    title: 'DRA 结构化分配六步：四 kinds + claim.status.allocation',
    svg: draAllocationFlow,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    replacesBlock: 1,
    title: 'IMEX ComputeDomain 五步链：72-GPU NVLink 域 CR 编排',
    svg: imexComputeDomainChain,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/03-dra-topology-aware-allocation',
    afterHeading: /^## 4\. /,
    title: 'NUMA 准入不变式：min(64,40) = 40 GB/s × R_slow = 1 + 0.6f',
    svg: numaAdmissionAccount,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    replacesBlock: 0,
    title: '运行时栈两代注入 + 启动账：热 21.05 s（拉取 95%）/ 冷 83.05 s',
    svg: runtimeStackBoot,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    replacesBlock: 1,
    title: '组件依赖 DAG：升级顺序 = 拓扑序（σ 见证九边全前向）',
    svg: componentDependencyDag,
  },
  {
    dim: 'cluster',
    slug: '01-gpu-resource-model/04-gpu-operator-runtime-stack',
    afterHeading: /^## 3\. /,
    title: 'GPU Operator 双轨互斥：GPUCluster（DRA）vs ClusterPolicy（计数）',
    svg: operatorDualTrack,
  },
];
