// cluster P4（04-ray-rl-orchestration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p01.mjs（纸面手稿 + 朱砂印章红）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W2 章 fix 闭环后产图）：caption 与章正文同步——
// STRICT_PACK 空闲口径 F_gpu = A_gpu − U_used（非总 allocatable，命题 1）/ 四 CRD 以列表四项为准 /
// backoffLimit 两级（spec 0 / submitterConfig 2）/ GCS FT worker 600 > head 60 /
// bytes_tok 9B（4.2 最小载荷）vs b_tok 12B（4.4 含元数据 3B，跨章互注不互推）/
// world = 1 + engines×TP = 13 / rank0 单发送方扩卡不加速 / 检测下界 4.295×7≈30.1s /
// Q = Δ̄·b（平均 staleness，Little 版本时钟）/ 守恒 G = min(1,c/b) / τ_t = 10.486 s（舍入 10.49 会得 48.81）/
// λ_rm = 48.83 traj/s（Θ 已含组大小不乘 n_grp）/ n_RM = 11。
// census：4.1 block0 KubeRay 拓扑；4.2 block0 RL 组件拓扑；4.3 block0 NCCL 广播组 / block1 AReaL 四组件；
//         4.4 block0 数据管线全景。（4.4 block1 key 字面格式 = code 豁免）
// 签名插入：4.1 §5 STRICT_PACK / §7 GCS FT；4.2 §4 colocate vs 分离 / §5 experience 账；
//           4.3 §3.2 失败四环 / §5.3 staleness 四机制；4.4 §6 背压吞吐账。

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
 * 4.1 §4（block 0）— KubeRay RayCluster 拓扑：head/worker Pod + Service
 * ============================================================ */
function kuberayTopology() {
  const UID = 'c4a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'KubeRay 拓扑：每个 Ray 节点 = 一个 Pod —— head/worker 经 Service 解耦，Pod 重建 IP 变、名不变', { size: 12, color: 'var(--ink-soft)' }));

  const sub = node({ id: 'sub', x: 36, y: 60, w: 200, h: 52, role: 'op', title: 'RayJob submitter', sub: 'K8s Job Pod · 跑 ray job submit', titleSize: 11.5, subSize: 8 });
  nodes.push(sub); body.push(sub.svg);

  body.push(zone({ x: 300, y: 44, w: 384, h: 116, label: 'head Pod（num-cpus:"0" 不跑 task/actor）' }));
  const dash = node({ id: 'dash', x: 316, y: 76, w: 110, h: 40, role: 'proj', title: 'dashboard', sub: ':8265 job API', mono: true, titleSize: 10, subSize: 7.5 });
  const gcs = node({ id: 'gcs', x: 440, y: 76, w: 110, h: 40, role: 'attn', title: 'GCS', sub: ':6379 元数据', mono: true, titleSize: 11, subSize: 7.5 });
  const cli = node({ id: 'cli', x: 564, y: 76, w: 104, h: 40, role: 'data', title: 'client', sub: ':10001', mono: true, titleSize: 11, subSize: 7.5 });
  nodes.push(gcs, dash, cli); body.push(gcs.svg, dash.svg, cli.svg);
  body.push(cap(316, 140, '[autoscaler sidecar]（enableInTreeAutoscaling 时注入，head 变两容器）', { size: 8 }));

  body.push(edge(sub, dash, { nodes, portFrom: sub.right, portTo: dash.left, pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(dash.left[0], dash.left[1], 1, 0));
  body.push(cap(36, 44, 'ray job submit --address=', { mono: true, size: 8 }));
  body.push(cap(36, 54, 'http://<name>-head-svc:8265', { mono: true, size: 8 }));

  const svc = node({ id: 'svc', x: 300, y: 192, w: 384, h: 40, role: 'norm', title: '<name>-head-svc（ClusterIP）', sub: 'Service DNS 名不变 —— head Pod 可重建（§7 GCS FT）', mono: true, titleSize: 11, subSize: 7.5 });
  nodes.push(svc); body.push(svc.svg);
  body.push(edge(dash, svc, { nodes, portFrom: [492, 160], portTo: svc.top, pulse: true, dur: 1.0, delay: 0.4, uid: UID, eid: 'h' }));
  body.push(arrowHead(svc.top[0], svc.top[1], 0, 1));

  body.push(zone({ x: 36, y: 264, w: 648, h: 104 }));
  body.push(cap(52, 360, 'worker Pods（每 Pod = 一个 Ray 节点）', { size: 8.5 }));
  const ws = [0, 1, 2, 3].map((k) => {
    const n = node({ id: `w${k}`, x: 52 + k * 156, y: 296, w: 140, h: 48, role: 'cache', title: `worker Pod ${k}`, sub: 'raylet + 8 GPU', mono: true, titleSize: 10.5, subSize: 8 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  ws.forEach((w, k) => {
    body.push(edge(svc, w, { nodes, portFrom: [492, 232], portTo: w.top, pulse: true, dur: 1.1, delay: 0.8 + k * 0.25, uid: UID, eid: `w${k}` }));
    body.push(arrowHead(w.top[0], w.top[1], 0, 1));
  });
  body.push(cap(360, 356, 'ray start --address=<head-svc>:6379（不直连 Pod IP）', { mono: true, size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 392, '四 CRD：RayCluster（全部 Pod）/ RayJob（集群+job）/ RayService（Serve 部署图）/ RayCronJob（周期）', { size: 9.5 }));
  body.push(cap(36, 410, 'prose 写「3 CRDs」列表实为四项，以列表为准；资源翻译：Pod nvidia.com/gpu:8 → Ray 节点 num-gpus=8 逻辑量', { size: 9.5 }));
  body.push(cap(36, 428, 'K8S 管「Pod 拿到几张卡」，Ray 管「卡内/卡间怎么放 actor」（分数精度 0.0001）；RayJob spec backoffLimit 默认 0（每次 retry 新建集群）', { size: 9.5 }));
  body.push(cap(36, 446, 'vs submitterConfig.backoffLimit 默认 2（提交重试）—— 两级勿混；suspend 是 Kueue 抓手（§8），用 Kueue 时勿手动改', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 462, body, { label: 'KubeRay 拓扑：RayJob submitter 经 head-svc 8265 端口提交 job，head Pod 跑 GCS 6379 dashboard 8265 client 10001 与 autoscaler sidecar，worker Pods 经 head-svc ClusterIP 的 DNS 名 ray start 连 head，每 Pod 一个 raylet 加 8 GPU；K8S 资源翻译成 Ray 逻辑资源' }).svg();
}

/* ============================================================
 * 4.1 §5（afterHeading）— STRICT_PACK 容量约束：空闲口径 F_gpu
 * ============================================================ */
function strictPackCapacity() {
  const UID = 'c4b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'STRICT_PACK 节点容量约束（命题 1）：b·g ≤ F_gpu = A_gpu − U_used —— 判据用空闲数，非总 allocatable', { size: 12, color: 'var(--ink-soft)' }));

  // 左：空节点
  body.push(zone({ x: 36, y: 48, w: 316, h: 180, label: '空节点（U_used=0 → F_gpu = A_gpu = 8）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 52 + c * 72, y = 80 + r * 38;
    body.push(`<g class="dia-node dia-node-norm"><rect x="${x}" y="${y}" width="64" height="30" rx="6"/></g>`);
    body.push(cap(x + 32, y + 19, `GPU${k}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(52, 176, 'b=8, g=1 → 8×1 = 8 ≤ 8 ✓ 一个 PG 恰好占满一节点', { mono: true, size: 9 }));
  body.push(cap(52, 192, 'verl：每节点一个 STRICT_PACK PG · 按 node IP 排序', { size: 8.5 }));
  body.push(cap(52, 212, 'b=16, g=1 → 16 > 8 ✗ 建不出（硬约束禁跨节点）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  // 右：占用节点反例
  body.push(zone({ x: 368, y: 48, w: 316, h: 180, tone: 'seal', label: '占用节点反例（A_gpu=8 · U_used=6）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 384 + c * 72, y = 80 + r * 38;
    const used = k < 6;
    body.push(`<g class="dia-node dia-node-${used ? 'attn' : 'norm'}"><rect x="${x}" y="${y}" width="64" height="30" rx="6"/></g>`);
    body.push(cap(x + 32, y + 19, used ? '已占' : `GPU${k}`, { mono: true, size: 8, anchor: 'middle', color: used ? 'var(--seal-deep)' : undefined }));
  }
  body.push(cap(384, 176, 'F_gpu = 8 − 6 = 2；b=8, g=1 → 8 > 2 → PG pending', { mono: true, size: 9 }));
  body.push(cap(384, 192, '8 ≤ A_gpu=8 看似满足 —— 用总设备数判会误判可建', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 212, '已预留的卡不能再被新 PG 预留（原子性：整组不预留）', { size: 8.5 }));

  const f1 = node({ id: 'f1', x: 36, y: 248, w: 316, h: 52, role: 'norm', title: 'b·g ≤ F_gpu（式 1，充要条件）', sub: '原子创建：一个 bundle 放不下 → 整 PG 不预留任何资源', mono: true, titleSize: 11.5, subSize: 8 });
  const f2 = node({ id: 'f2', x: 368, y: 248, w: 316, h: 52, role: 'proj', title: '改 PACK（软，默认）→ 16 bundle 散 2 节点', sub: 'OpenRLHF：整角色组一个 PACK PG（launcher.py L251）', titleSize: 10.5, subSize: 8 });
  nodes.push(f1, f2); body.push(f1.svg, f2.svg);
  body.push(edge(f1, f2, { nodes, pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(f2.left[0], f2.left[1], 1, 0));

  const pol = [
    ['p0', 'STRICT_PACK', '硬 · 全 bundle 单节点', 'attn'],
    ['p1', 'PACK', '软 · 尽量单节点（默认）', 'proj'],
    ['p2', 'SPREAD', '软 · 尽量独立节点', 'data'],
    ['p3', 'STRICT_SPREAD', '硬 · 每 bundle 独立节点', 'norm'],
  ];
  pol.forEach(([id, title, sub, role], i) => {
    const n = node({ id, x: 36 + i * 168, y: 320, w: 156, h: 44, role, title, sub, mono: true, titleSize: 10, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
  });

  body.push(cap(36, 392, 'bundle 序 ≠ 物理 GPU rank 序（docs Note：相邻 bundle 未必映射相邻物理 GPU）—— 亲和靠拓扑标签或框架自排', { size: 9.5 }));
  body.push(cap(36, 410, 'topology_strategy（alpha）：ray.io/gpu-domain 按拓扑标签分组候选节点，值内再套节点级策略（默认 PACK）', { size: 9.5 }));
  body.push(cap(36, 428, 'K8S 经 Downward API 注入 nvidia.com/gpu.clique 节点标签（NVLink 域标识）；标签级目前只支持 STRICT_PACK', { size: 9.5 }));
  body.push(cap(36, 446, 'verl 每节点一 PG 隐含「该节点 GPU 未被其他池预留」（ResourcePoolManager 池间互斥，4.2 §3）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 464, 'gang 不变式 a_i∈{0,k_i} 的 Ray 层对应物（recap 2.1）：PG 原子创建 = 整组资源原子准入', { size: 9.5 }));

  return scene(720, 480, body, { label: 'STRICT_PACK 容量约束：空节点 8 bundle 乘 1 GPU 恰好占满 8 卡可建，16 bundle 超 8 建不出须改 PACK 散两节点；占用节点反例 allocatable 8 已占 6 空闲只有 2，用总设备数判会误判，命题 1 判据用空闲数 F_gpu 等于 A_gpu 减 U_used；四策略硬软对照' }).svg();
}

/* ============================================================
 * 4.1 §7（afterHeading）— GCS FT：head 故障恢复时间账
 * ============================================================ */
function gcsFtRecovery() {
  const UID = 'c4c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'GCS FT：head 故障从「集群致命」降为「几十秒级 head 恢复」—— 前提 worker 超时 600 s > head 恢复时间', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 44, w: 648, h: 100, label: '无 GCS FT（默认全存内存 · fate-sharing：GCS 死则整集群死）' }));
  const bad = [
    ['b0', 'GCS 进程死', ''],
    ['b1', 'head 60 s 后死', 'reconnect_timeout'],
    ['b2', 'head 重启', 'restartPolicy'],
    ['b3', 'worker 重连', '新 head 状态已丢'],
    ['b4', 'unknown workers', '全部终止'],
  ].map(([id, title, sub], i) => {
    const n = node({ id, x: 52 + i * 124, y: 76, w: 112, h: 44, role: i === 4 ? 'attn' : 'plain', title, sub, titleSize: 9.5, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(bad[i], bad[i + 1], { nodes, pulse: true, dur: 0.9, delay: i * 0.3, uid: UID, eid: `b${i}` }));
    body.push(arrowHead(bad[i + 1].left[0], bad[i + 1].left[1], 1, 0));
  }
  body.push(cap(52, 134, '集群状态丢失 → worker 全终止 → 作业须从 checkpoint 重建（分钟级，恢复账归 3.3）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 160, w: 648, h: 106, label: '有 GCS FT（Redis）：状态持久化到高可用 Redis，worker 重连后不被终止' }));
  const good = [
    ['g0', 52, 140, 'GCS 状态 → Redis', '持久化'],
    ['g1', 232, 120, 'head 重启', 'GCS 进程恢复'],
    ['g2', 392, 140, '从 Redis 取回', '全部元数据'],
    ['g3', 572, 100, 'worker 重连', '不被终止'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 192, w, h: 44, role: 'norm', title, sub, titleSize: 10, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(good[i], good[i + 1], { nodes, pulse: true, dur: 1.0, delay: 0.4 + i * 0.35, uid: UID, eid: `g${i}` }));
    body.push(arrowHead(good[i + 1].left[0], good[i + 1].left[1], 1, 0));
  }
  body.push(cap(52, 252, 'KubeRay 注入 worker RAY_gcs_rpc_server_reconnect_timeout_s=600，head 默认 60 —— worker 超时必须长于 head，否则 FT 失效', { size: 8.5 }));

  body.push(cap(36, 292, 'R_gcs = t_detect + t_head + t_reload + t_reconnect（式 3，教学分解）', { mono: true, size: 9.5 }));
  body.push(bars({ x: 36, y: 300, h: 18, unit: 8, segs: [{ w: 5, tone: 'soft' }, { w: 30, tone: 'warm' }, { w: 5, tone: 'soft' }, { w: 2, tone: 'ink' }] }));
  body.push(cap(400, 312, '5 + 30 + 5 + 2 = 42 s ≪ 600 s（worker 等得起）', { mono: true, size: 9.5, weight: '650' }));

  body.push(cap(36, 344, 'RocksDB 后端（alpha）：免 Redis，PVC {cluster}-gcs-pvc 挂 head /data/gcs，重调度后重 attach 同一卷从盘读回', { size: 9 }));
  body.push(cap(36, 362, '单写者约束：ReadWriteOnce + 单 head 副本（两并发写者损坏数据库）；卷按吞吐而非仅容量 sizing（每写 sync 到盘）', { size: 9 }));
  body.push(cap(36, 380, '官方推荐口径：GCS FT 用于 RayService（高可用）；其他负载「不推荐、兼容性不保证」—— RL 训练作业开启须自行验证', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 398, 'Redis 清理：v1.0.0 finalizer 强制 → v1.1.0+ best-effort（gate 可关）；externalStorageNamespace 缺省取集群 UID', { size: 9 }));

  return scene(720, 414, body, { label: 'GCS FT 对照：无容错时 GCS 死 head 60 秒后死，重启后 worker 被当 unknown workers 终止整集群重建；有 Redis 容错时 head 重启从 Redis 取回元数据 worker 不终止，恢复时间 5 加 30 加 5 加 2 等于 42 秒远小于 worker 600 秒超时；RocksDB alpha 后端单写者' }).svg();
}

/* ============================================================
 * 4.2 §2（block 0）— RL 集群组件拓扑（分离部署形态）
 * ============================================================ */
function rlComponentTopology() {
  const UID = 'c4d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'RL 集群组件拓扑（分离部署形态）：四类组件作为 Ray actor 组或服务 —— buffer 载体一律 CPU 侧', { size: 12, color: 'var(--ink-soft)' }));

  const drv = node({ id: 'drv', x: 250, y: 48, w: 220, h: 44, role: 'op', title: 'single-controller（driver）', sub: '不占 GPU · dispatch/collect 控制消息', titleSize: 10.5, subSize: 7.5 });
  nodes.push(drv); body.push(drv.svg);

  const ro = node({ id: 'ro', x: 36, y: 140, w: 200, h: 64, role: 'attn', title: 'rollout pool', sub: 'vLLM×m · 独立卡池', titleSize: 12, subSize: 8.5 });
  const tr = node({ id: 'tr', x: 484, y: 140, w: 200, h: 64, role: 'proj', title: 'train pool', sub: 'Megatron / FSDP', titleSize: 12, subSize: 8.5 });
  const rw = node({ id: 'rw', x: 36, y: 280, w: 200, h: 64, role: 'data', title: 'reward service', sub: 'RM / 规则 / 沙箱 HTTP', titleSize: 12, subSize: 8.5 });
  const bf = node({ id: 'bf', x: 484, y: 280, w: 200, h: 64, role: 'cache', title: 'replay buffer', sub: 'CPU 存储 / Ray actor', titleSize: 12, subSize: 8.5 });
  nodes.push(ro, tr, rw, bf); body.push(ro.svg, tr.svg, rw.svg, bf.svg);

  // 控制面（driver → 四组件；reward/buffer 走外缘避免穿卡）
  body.push(edge(drv, ro, { nodes, portFrom: drv.bottom, portTo: ro.top, dash: true, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'c0' }));
  body.push(arrowHead(ro.top[0], ro.top[1], 0, 1));
  body.push(edge(drv, tr, { nodes, portFrom: drv.bottom, portTo: tr.top, dash: true, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'c1' }));
  body.push(arrowHead(tr.top[0], tr.top[1], 0, 1));
  const cl = 'M 250 70 H 20 V 312 H 36';
  body.push(`<path class="dia-edge dash" d="${cl}"/>`);
  body.push(pathPulse(cl, { dur: 1.6, delay: 0.4 }));
  body.push(arrowHead(36, 312, 1, 0));
  const cr = 'M 470 70 H 700 V 312 H 684';
  body.push(`<path class="dia-edge dash" d="${cr}"/>`);
  body.push(pathPulse(cr, { dur: 1.6, delay: 0.6 }));
  body.push(arrowHead(684, 312, -1, 0));

  // 数据面
  body.push(edge(tr, ro, { nodes, portFrom: tr.left, portTo: ro.right, pulse: true, strong: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'w' }));
  body.push(arrowHead(ro.right[0], ro.right[1], -1, 0));
  body.push(cap(360, 160, '权重 train→rollout（编排归 4.3）', { size: 8.5, anchor: 'middle' }));
  body.push(edge(ro, rw, { nodes, portFrom: ro.bottom, portTo: rw.top, pulse: true, dur: 1.1, delay: 1.0, uid: UID, eid: 'resp' }));
  body.push(arrowHead(rw.top[0], rw.top[1], 0, 1));
  body.push(cap(146, 246, 'response', { mono: true, size: 8.5 }));
  body.push(edge(ro, bf, { nodes, portFrom: [160, 204], portTo: [484, 300], pulse: true, strong: true, dur: 1.5, delay: 1.2, uid: UID, eid: 'exp' }));
  body.push(arrowHead(484, 300, 1, 0));
  body.push(cap(300, 240, 'experience（tokens+logprobs+mask）', { size: 8.5, anchor: 'middle' }));
  body.push(edge(rw, bf, { nodes, portFrom: rw.right, portTo: [484, 324], pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'sc' }));
  body.push(arrowHead(484, 324, 1, 0));
  body.push(cap(360, 306, 'score', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge(bf, tr, { nodes, portFrom: bf.top, portTo: tr.bottom, pulse: true, dur: 1.1, delay: 1.8, uid: UID, eid: 'samp' }));
  body.push(arrowHead(tr.bottom[0], tr.bottom[1], 0, -1));
  body.push(cap(594, 246, '采就绪 batch', { size: 8.5 }));

  body.push(cap(36, 372, '正例：verl V1 separate_async —— rollout 独立 standalone 池、train 放 trainer 节点、reward 可独立池、buffer 走 TransferQueue', { size: 9.5 }));
  body.push(cap(36, 390, '边界反例：replay buffer 放 GPU 显存 —— experience 是 CPU 侧数据（token ids/logprobs），占显存挤掉 KV cache 与训练状态', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 408, 'verl 放置：RayResourcePool + ray.util.placement_group（无 RayPlacementGroup 类）；每节点一 STRICT_PACK PG，bundle {CPU:3, GPU:1}', { size: 9 }));
  body.push(cap(36, 426, 'WorkerDict 进程合并（一个 actor 实例化全部角色类，省冗余 CUDA context）；OpenRLHF 对照：整组 PACK（软）+ 分数 GPU 0.25（四角色共一卡）', { size: 9 }));
  body.push(cap(36, 444, '默认策略差异是放置语义对照锚（4.1 §5）：verl STRICT_PACK 硬保节点内 locality，OpenRLHF PACK 软允许跨节点散开', { size: 9.5 }));

  return scene(720, 460, body, { label: 'RL 集群组件拓扑分离形态：single-controller driver 不占 GPU 经 dispatch collect 控制 rollout pool train pool reward service replay buffer 四组件；数据面权重 train 到 rollout，experience 与 score 入 buffer，buffer 采就绪 batch 供 train；buffer 载体一律 CPU 侧' }).svg();
}

/* ============================================================
 * 4.2 §4（afterHeading）— colocate vs 分离：异步重叠解除串行空闲
 * ============================================================ */
function colocateVsSeparate() {
  const UID = 'c4e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'colocate vs 分离：异步重叠解除串行空闲 —— 决策变量从「切换/同步开销比」移到「staleness 容忍 + 卡数预算」', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 316, h: 150, label: 'sync colocate（hybrid engine，默认）' }));
  const co = node({ id: 'co', x: 52, y: 84, w: 284, h: 48, role: 'attn', title: 'actor + rollout 同卡时分', sub: 'sleep/wake 切换 · naive 后端（3D-HybridEngine）', titleSize: 11, subSize: 8 });
  nodes.push(co); body.push(co.svg);
  body.push(cap(52, 156, '省卡（高分配复用）但付切换 s 与串行', { size: 8.5 }));
  body.push(cap(52, 172, '同步分离：两池交替空闲，max(T_r,T_t)+r', { size: 8.5 }));

  body.push(zone({ x: 368, y: 48, w: 316, h: 150, label: 'separate_async（独立池 + 重叠满载）' }));
  const rp = node({ id: 'rp', x: 384, y: 84, w: 130, h: 48, role: 'proj', title: 'rollout 池', sub: '持续超前生产', titleSize: 11, subSize: 8 });
  const tp = node({ id: 'tp', x: 538, y: 84, w: 130, h: 48, role: 'norm', title: 'train 池', sub: '从 buffer 取样本', titleSize: 11, subSize: 8 });
  nodes.push(rp, tp); body.push(rp.svg, tp.svg);
  body.push(edge(rp, tp, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'ov' }));
  body.push(arrowHead(tp.left[0], tp.left[1], 1, 0));
  body.push(cap(526, 156, '两池重叠满载，迭代时间由训练相主导（命题 1）', { size: 8.5 }));
  body.push(cap(526, 172, '付跨集群广播 r · staleness 在预算内', { size: 8.5 }));

  const p1 = node({ id: 'p1', x: 36, y: 218, w: 648, h: 52, role: 'norm', title: '命题 1：稳态产出 ≥ 消费 且 staleness 在预算内 → 训练卡不再等 rollout', sub: '端到端迭代时间由训练相主导，而非同步 max(T_r,T_t)+r；超前量受 staleness 预算约束，权重同步每 parameter_sync_step 一次摊薄', titleSize: 11, subSize: 8 });
  nodes.push(p1); body.push(p1.svg);

  body.push(cap(36, 296, 'verl V1 官方基准（4 节点 Qwen3.5-35B-A3B · 150 步）：', { size: 9.5 }));
  const bench = [
    ['sync', 22.79, 'soft', '22.79 h'],
    ['colocate_async', 14.72, 'warm', '14.72 h（−35.4%）'],
    ['separate_async', 14.10, 'seal', '14.10 h（−38.1%）'],
  ];
  bench.forEach(([lab, v, tone, note], i) => {
    const y = 306 + i * 28;
    body.push(cap(190, y + 14, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.5).toFixed(1)}" x="200" y="${y}" width="${(v * 14).toFixed(0)}" height="18" rx="3"/>`);
    body.push(cap(200 + v * 14 + 8, y + 14, note, { mono: true, size: 9, color: tone === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(cap(36, 402, 'separate_async ≈ colocate_async（14.10 vs 14.72 h）—— 收益主要来自异步重叠而非分卡本身；2r<s 判据只管平衡同步（坑注）', { size: 9 }));
  body.push(cap(36, 420, '决策：卡数紧·模型小·严格 on-policy → sync colocate；卡数够·长 CoT 长尾重·容忍 staleness → separate_async；中间 → colocate_async', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 438, '放置谱系 verl 五档：sync colocate / V1 colocate_async / V1 separate_async / v0 one_step_off / v0 fully_async', { size: 8.5 }));
  body.push(cap(36, 456, 'v0 两档 experimental（HEAD 迁 verl-recipe，pin v0.9.1）；OpenRLHF 两档：Distributed（70B+ 默认）/ Hybrid Engine（--train.colocate_all）', { size: 8.5 }));

  return scene(720, 472, body, { label: 'colocate 与分离对照：sync colocate 同卡时分省卡但付切换与串行，separate_async 独立池重叠满载迭代由训练相主导；命题 1 异步重叠解除串行空闲，官方基准 sync 22.79 小时 colocate_async 14.72 小时 separate_async 14.10 小时，收益来自重叠而非分卡；2r 小于 s 只管平衡同步' }).svg();
}

/* ============================================================
 * 4.2 §5（afterHeading）— experience 带宽账：1.8 MB/s ≪ 链路
 * ============================================================ */
function experienceBandwidth() {
  const UID = 'c4f';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'experience 数据流带宽账：1.8 MB/s 比最慢链路还低约 4 个数量级 —— 文本 RL 数据面不是带宽瓶颈', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    ['n1', 36, 150, '512×8×4096', '= 1.678×10⁷ tokens/轮'],
    ['n2', 222, 150, '× bytes_tok 9 B', 'ids 4 + logprobs 4 + mask 1'],
    ['n3', 408, 130, '≈ 151 MB', '每轮 experience 体积'],
    ['n4', 574, 110, '÷ 83.9 s', '≈ 1.8 MB/s'],
  ].map(([id, x, w, title, sub]) => {
    const n = node({ id, x, y: 48, w, h: 56, role: 'data', title, sub, mono: true, titleSize: 12, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 128, 'BW_exp = n_prompt·G·L̄_out·bytes_tok / T_iter（式 1，T_iter ≈ T_roll = 83.9 s，recap inference 9.3 §7）', { mono: true, size: 9 }));

  // 链路对照（log10 刻度）
  body.push(cap(36, 158, '对照链路（HybridFlow 测试床口径；条长为 log₁₀ 刻度示意）：', { size: 9.5 }));
  const links = [
    ['节点内 NVLink', 5.78, 'soft', '600 GB/s = 6×10⁵ MB/s'],
    ['节点间', 4.40, 'soft', '25 GB/s = 2.5×10⁴ MB/s'],
    ['experience', 0.26, 'seal', '1.8 MB/s'],
  ];
  links.forEach(([lab, lv, tone, note], i) => {
    const y = 168 + i * 28;
    body.push(cap(190, y + 14, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(0.6 + i * 0.4).toFixed(1)}" x="200" y="${y}" width="${Math.max(4, lv * 66).toFixed(0)}" height="18" rx="3"/>`);
    body.push(cap(200 + Math.max(4, lv * 66) + 8, y + 14, note, { mono: true, size: 9, color: tone === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(cap(36, 262, '跨章互注：本章 bytes_tok = 9 B 是最小载荷（组件间搬运下界）；4.4 §3.1 b_tok = 12 B（加元数据/其他 3 B）—— 不互推', { size: 9, color: 'var(--seal-deep)' }));

  const b1 = node({ id: 'b1', x: 36, y: 282, w: 316, h: 52, role: 'attn', title: '瓶颈① driver 聚合内存', sub: 'v0 sync 整批 DataProto 过 driver 一手，规模一大吃紧', titleSize: 11.5, subSize: 8 });
  const b2 = node({ id: 'b2', x: 368, y: 282, w: 316, h: 52, role: 'attn', title: '瓶颈② 往返延迟', sub: 'single-controller 每阶段 dispatch/collect 一次 RPC 往返', titleSize: 11.5, subSize: 8 });
  nodes.push(b1, b2); body.push(b1.svg, b2.svg);

  body.push(cap(36, 362, '优化方向不是换更快链路，而是把聚合点从 driver 卸载到分布式 CPU 存储（TransferQueue：tag→meta / value→storage，4.4）', { size: 9.5 }));
  body.push(cap(36, 380, '勿混 inference 侧 KV cache 带宽瓶颈（PD 分离，inference 8.3）：experience 是 CPU 侧数据，带宽需求低但体积随规模线性涨', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 396, body, { label: 'experience 带宽账：512 prompt 乘组大小 8 乘 4096 token 得 1.678 乘 10 的 7 次方 token，乘每 token 9 字节得 151 MB，除以 83.9 秒得 1.8 MB/s，比节点间 25 GB/s 低约 4 个数量级；瓶颈在 driver 聚合内存与 RPC 往返延迟，对策控制面数据面分离；bytes_tok 9B 与 4.4 的 12B 跨章互注' }).svg();
}

/* ============================================================
 * 4.3 §2.1（block 0）— OpenRLHF NCCL 广播组：rank0 单发送方
 * ============================================================ */
function ncclBroadcastGroup() {
  const UID = 'c4g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'OpenRLHF NCCL 广播组：rank0 单发送方 —— world = 1 + engines×TP = 13（v0.12.0）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 300, h: 150, label: '训练侧（DeepSpeed ZeRO-3）' }));
  const r0 = node({ id: 'r0', x: 52, y: 84, w: 80, h: 48, role: 'attn', title: 'rank0', sub: '唯一发送方', mono: true, titleSize: 11, subSize: 7.5 });
  const r1 = node({ id: 'r1', x: 148, y: 84, w: 80, h: 48, role: 'plain', title: 'rank1', sub: '只参与 gather', mono: true, titleSize: 11, subSize: 7 });
  const r2 = node({ id: 'r2', x: 244, y: 84, w: 76, h: 48, role: 'plain', title: 'rank2…', sub: '只参与 gather', mono: true, titleSize: 11, subSize: 7 });
  nodes.push(r0, r1, r2); body.push(r0.svg, r1.svg, r2.svg);
  body.push(edge(r1, r0, { nodes, portFrom: r1.left, portTo: r0.right, pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'g1' }));
  body.push(arrowHead(r0.right[0], r0.right[1], -1, 0));
  body.push(edge(r2, r1, { nodes, portFrom: r2.left, portTo: r1.right, pulse: true, dur: 0.9, delay: 0.2, uid: UID, eid: 'g2' }));
  body.push(arrowHead(r1.right[0], r1.right[1], -1, 0));
  body.push(cap(52, 156, '① ZeRO-3 gather：分片 → rank0 全量', { size: 8.5 }));
  body.push(cap(52, 172, '其余训练 rank 只参与 gather，不当发送方', { size: 8.5 }));

  body.push(zone({ x: 368, y: 48, w: 316, h: 150, label: '推理侧（vLLM 引擎组 · 3 engines × TP=4）' }));
  const eng = [0, 1, 2].map((k) => {
    const n = node({ id: `e${k}`, x: 384 + k * 102, y: 84, w: 92, h: 48, role: 'proj', title: `engine${k}`, sub: 'TP=4 · 4 worker', mono: true, titleSize: 10, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(cap(384, 156, '② 每个 vLLM worker 收全量权重', { size: 8.5 }));
  body.push(cap(384, 172, 'world = 1 + 3×4 = 13 ranks', { mono: true, size: 8.5 }));

  // broadcast bus：rank0 → 右缘单 riser 上行至 y140 空带再水平分配 + 短 stub（避免 riser 穿推理侧 caption）
  const bus = 'M 92 132 V 212 H 660 V 140 H 430';
  body.push(`<path class="dia-edge strong" d="${bus}"/>`);
  body.push(pathPulse(bus, { dur: 2.2, delay: 0.5 }));
  [430, 532, 634].forEach((x) => {
    body.push(`<path class="dia-edge strong" d="M ${x} 140 V 132"/>`);
    body.push(arrowHead(x, 132, 0, -1));
  });
  body.push(pathPulse('M 634 140 V 132', { dur: 0.6, delay: 2.0 }));
  body.push(cap(250, 206, '② NCCL broadcast(src=0) · 512 MiB chunk', { mono: true, size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 240, '路径开关（L158）：colocate_all ∧ ¬async → CUDA IPC（同卡零拷贝，packed buffer = max(512 MiB, 最大 tensor)）；否则 NCCL', { size: 9 }));

  const b1 = node({ id: 'b1', x: 36, y: 258, w: 316, h: 52, role: 'norm', title: 't_sync ≥ 2N_a/BW = rank0 出口下界', sub: '70B bf16 140 GB @25 GB/s → 5.6 s（recap training 8.5 式 2）', mono: true, titleSize: 11, subSize: 8 });
  const b2 = node({ id: 'b2', x: 368, y: 258, w: 316, h: 52, role: 'attn', title: '训练侧扩卡不加速（单点出口）', sub: '16→32 卡：nixl 21.1→19.8 / nccl 21.7→21.5 s（持平，RFC）', titleSize: 11, subSize: 8 });
  nodes.push(b1, b2); body.push(b1.svg, b2.svg);
  body.push(edge(b1, b2, { nodes, pulse: true, dur: 1.3, delay: 1.8, uid: UID, eid: 'b' }));
  body.push(arrowHead(b2.left[0], b2.left[1], 1, 0));

  body.push(cap(36, 338, '破局① delta_sharded 稀疏化：payload 2N_a→1–3%（>99% BF16 字节逐步不变；RL 更新稀疏，预训练每步全量更新）', { size: 9 }));
  body.push(cap(36, 356, '235B 实测 11.4–14.9 s vs nccl 246–266 s，~21×（H100，8+2 节点，gen TP16，offload on —— 基线含 offload 全量物化成本）', { size: 9 }));
  body.push(cap(36, 374, '破局② sharded_nixl 多发送方：每 rank 直接 WRITE 自己 shard 进 rollout buffer，无 all-gather / 无 NCCL 组', { size: 9 }));
  body.push(cap(36, 392, '235B 6.35 s vs nixl 21.1 / nccl 21.7 s（B300，400 Gb/s RoCE，GDR，16→16）—— 破单点出口因子', { size: 9 }));
  body.push(cap(36, 410, '三套 235B 数字勿横比：fully_async 消融 23.70 s（H20，64+64）/ delta 246–266 s（H100 offload on）/ sharded_nixl 21.7 s（B300）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 428, 'verl checkpoint_engine 六后端：单发送方是 nccl/nixl 共同结构；后端选择 = 弹性×拓扑×硬件（nccl Low 重建组 / nixl High 动态 ring）', { size: 9 }));
  body.push(cap(36, 446, 'broadcast_to_vllm 锚 L431（旧锚 L409 已漂移，inference 9.3 §7 引的是重构前双路径）；v0.12.0 一次 send_weights() = 一轮同步', { size: 9 }));

  return scene(720, 462, body, { label: 'OpenRLHF NCCL 广播组：训练侧 ZeRO-3 gather 把分片聚回 rank0，rank0 作为唯一发送方 broadcast 到三个 vLLM 引擎各四个 worker，world 等于 1 加 3 乘 4 等于 13；colocate 且非 async 改走 CUDA IPC；单发送方出口下界 70B 跨节点 5.6 秒，训练扩卡不加速，破局靠稀疏化 delta 与多发送方 sharded_nixl' }).svg();
}

/* ============================================================
 * 4.3 §3.2（afterHeading）— weight sync 失败四环：检测主导
 * ============================================================ */
function weightSyncFailureRings() {
  const UID = 'c4h';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'weight sync 失败四环：检测环主导（≈70%）—— nccl 弹性 Low 须重建组，nixl 省重建环但不省检测环', { size: 12, color: 'var(--ink-soft)' }));

  const rings = [
    ['f0', '检测', '≥30.1 s', '4.295 s × 7 重试窗口', 'attn'],
    ['f1', '隔离', '2 s', 'GCS 标死亡 / 释 bundle / LB 摘除', 'op'],
    ['f2', '重建', '5 s', 'rendezvous + ncclCommInitRank', 'proj'],
    ['f3', '重同步', '≥5.6 s', '70B@25 GB/s 全量广播', 'norm'],
  ].map(([id, title, sub, note, role], i) => {
    const n = node({ id, x: 36 + i * 166, y: 48, w: 150, h: 56, role, title, sub, mono: true, titleSize: 12, subSize: 10 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(36 + i * 166 + 75, 122, note, { size: 7.5, anchor: 'middle' }));
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(rings[i], rings[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.4, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(rings[i + 1].left[0], rings[i + 1].left[1], 1, 0));
  }

  body.push(cap(36, 152, 'R_sync ≥ 30.1 + 2 + 5 + 5.6 = 42.7 s（教学构造，检测环取传输下界）', { mono: true, size: 9.5, weight: '650' }));
  body.push(bars({ x: 36, y: 160, h: 18, unit: 12, segs: [{ w: 30.1, tone: 'seal' }, { w: 2, tone: 'soft' }, { w: 5, tone: 'soft' }, { w: 5.6, tone: 'warm' }] }));
  body.push(cap(580, 172, '检测 ≈70%', { size: 9, color: 'var(--seal-deep)', weight: '650' }));

  const p1 = node({ id: 'p1', x: 36, y: 204, w: 316, h: 52, role: 'attn', title: '命题 1：rank0 死 → 整同步组失效', sub: '单发送方把 rank0 做成跨组单点（训练组 + 广播组）', titleSize: 11, subSize: 8 });
  const p2 = node({ id: 'p2', x: 368, y: 204, w: 316, h: 52, role: 'norm', title: '多发送方：单 rank 死只影响其 shard', sub: '接收方按 ownership 知缺哪块（边界：某层全部 expert 在死 rank）', titleSize: 10.5, subSize: 7.5 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);

  body.push(cap(36, 284, '30.1 s 里整同步组阻塞：trainer 推不了下一步，其余 rollout 收不到新权重 —— 1 GB 正常传输 20 ms，超时等待 4.3 s 是其 215 倍（recap gpu 9.3）', { size: 9 }));
  body.push(cap(36, 302, '想更快发现不能靠调小 IB_TIMEOUT（过小误判拥塞丢包）—— 靠应用层心跳 / 版本探针在传输层报错之前主动探测', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 320, '两个组是独立 communicator：广播组失败本身不拖垮训练组；但 rank0 是两组成员，进程死亡同时打击两组', { size: 9.5 }));

  return scene(720, 336, body, { label: 'weight sync 失败恢复四环：检测至少 30.1 秒是 4.295 秒乘 7 次重试窗口，隔离 2 秒，重建 5 秒，重同步至少 5.6 秒，总计至少 42.7 秒检测环占七成；命题 1 单发送方 rank0 死亡整组失效，多发送方单 rank 死只影响其 shard；nixl 弹性 High 省重建环不省检测环' }).svg();
}

/* ============================================================
 * 4.3 §4.1（block 1）— AReaL 完全异步四组件 + interruptible generation
 * ============================================================ */
function arealAsyncTopology() {
  const UID = 'c4i';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'AReaL 完全异步四组件（论文 §4.1 口径 v5）：rollout / 训练完全解耦独立推进 —— interruptible generation', { size: 12, color: 'var(--ink-soft)' }));

  const ds = node({ id: 'ds', x: 36, y: 56, w: 120, h: 44, role: 'data', title: 'prompt dataset', titleSize: 10.5 });
  const rc = node({ id: 'rc', x: 200, y: 56, w: 180, h: 44, role: 'op', title: 'Rollout Controller', sub: '桥接三者 · 读 dataset', titleSize: 10.5, subSize: 7.5 });
  const rw = node({ id: 'rw', x: 440, y: 56, w: 244, h: 44, role: 'attn', title: 'Interruptible Rollout Worker', sub: '持续生成，不等训练', titleSize: 10.5, subSize: 7.5 });
  const bf = node({ id: 'bf', x: 440, y: 148, w: 244, h: 44, role: 'cache', title: 'Replay Buffer', sub: '攒够 batch · 数据只用一次', titleSize: 11, subSize: 7.5 });
  const tr = node({ id: 'tr', x: 200, y: 148, w: 180, h: 44, role: 'proj', title: 'Trainer Workers', sub: '持续采样攒批即更新', titleSize: 10.5, subSize: 7.5 });
  const st = node({ id: 'st', x: 36, y: 148, w: 120, h: 44, role: 'norm', title: 'distributed', sub: 'storage（参数）', titleSize: 10, subSize: 7.5 });
  nodes.push(ds, rc, rw, bf, tr, st); body.push(ds.svg, rc.svg, rw.svg, bf.svg, tr.svg, st.svg);

  body.push(edge(ds, rc, { nodes, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'd' }));
  body.push(arrowHead(rc.left[0], rc.left[1], 1, 0));
  body.push(edge(rc, rw, { nodes, pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 'gen' }));
  body.push(arrowHead(rw.left[0], rw.left[1], 1, 0));
  body.push(cap(410, 70, 'generate', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge(rw, bf, { nodes, portFrom: [650, 100], portTo: [650, 148], pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'traj' }));
  body.push(arrowHead(650, 148, 0, 1));
  body.push(cap(660, 128, '轨迹+reward', { size: 8 }));
  body.push(edge(bf, tr, { nodes, portFrom: bf.left, portTo: tr.right, pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 'batch' }));
  body.push(arrowHead(tr.right[0], tr.right[1], -1, 0));
  body.push(cap(410, 162, '攒够 batch', { size: 8, anchor: 'middle' }));
  body.push(edge(tr, st, { nodes, portFrom: tr.left, portTo: st.right, pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'upd' }));
  body.push(arrowHead(st.right[0], st.right[1], -1, 0));
  body.push(cap(178, 162, '更新', { size: 8, anchor: 'middle' }));
  // update_weights 回路（controller → worker，下方走线）
  const uw = 'M 330 100 V 122 H 620 V 100';
  body.push(`<path class="dia-edge dash" d="${uw}"/>`);
  body.push(pathPulse(uw, { dur: 1.6, delay: 1.5 }));
  body.push(arrowHead(620, 100, 0, -1));
  body.push(cap(475, 116, 'update_weights（每次模型更新后 · 中断全部在途）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 36, y: 212, w: 648, h: 96, label: 'interruptible generation（中断粒度 = 全部在途，非选择性）' }));
  const ist = [
    ['i0', 52, '丢旧权重 KV', '旧权重算的 KV 丢弃'],
    ['i1', 268, '新权重重算前缀', '≈284 ms（prefill）'],
    ['i2', 484, '继续解码', '未完成序列至下次中断'],
  ].map(([id, x, title, sub]) => {
    const n = node({ id, x, y: 240, w: 180, h: 44, role: 'norm', title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(ist[0], ist[1], { nodes, pulse: true, dur: 1.0, delay: 1.8, uid: UID, eid: 'i0' }));
  body.push(arrowHead(ist[1].left[0], ist[1].left[1], 1, 0));
  body.push(edge(ist[1], ist[2], { nodes, pulse: true, dur: 1.0, delay: 2.1, uid: UID, eid: 'i1' }));
  body.push(arrowHead(ist[2].left[0], ist[2].left[1], 1, 0));
  body.push(cap(52, 298, '轨迹 = 跨版本 segment 拼接；前缀重建 ≈284 ms vs 重采 ≈41 s（~144×，recap inference 9.3 §5）；恢复路由：续跑请求重新入引擎，LB 按新版本分发', { size: 8.5 }));

  body.push(cap(36, 336, '论文部署：SGLang v0.4.6 + Megatron-Core v0.11.0 · SLURM · H800 64 节点×8 GPU · 节点间 RoCE 3.2 Tbps', { size: 9 }));
  body.push(cap(36, 354, '推理:训练 = 75:25（官方启发式，非从 80% profile 精确推出）；η=4（code）/ η=8（math）· 32B 用 48 节点 · 端到端 2.77× vs 同步（Table 1）', { size: 9 }));
  body.push(cap(36, 372, 'repo v2.1.1 三处版本差：调度器三后端 local/ray/slurm（Ray 是 repo 现状，论文时代 SLURM）；staleness 现名 rollout.max_head_offpolicyness', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, 'weight update 三模式 disk/xccl/AWEX；AReaL 2.0 四服务微服务：training / inference / agent / weight_update', { size: 9 }));
  body.push(cap(36, 408, 'PairRegistry 版本配对 = 跨服务 rendezvous；agent_service：Gateway→Router（session-affine）→DataProxy（Worker 1:1）→Worker', { size: 9 }));

  return scene(720, 424, body, { label: 'AReaL 完全异步四组件：Rollout Controller 读 dataset 调 generate 到 Interruptible Rollout Worker，轨迹加 reward 入 Replay Buffer，Trainer Workers 攒够 batch 更新参数存 distributed storage 数据只用一次，模型更新后 controller 调 update_weights 中断在途生成，丢旧 KV 新权重重算前缀继续解码，轨迹跨版本 segment 拼接；部署 75 比 25 卡数比端到端 2.77 倍' }).svg();
}

/* ============================================================
 * 4.3 §5.3（afterHeading）— staleness 四机制对照 + 守恒
 * ============================================================ */
function stalenessFourMechanisms() {
  const UID = 'c4j';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'staleness 编排四机制：同一预算，四个执行点 —— 守恒 G = min(1,c/b) 机制无关，机制只改损失形态与一致性', { size: 12, color: 'var(--ink-soft)' }));

  const q = node({ id: 'q', x: 36, y: 44, w: 648, h: 52, role: 'norm', title: 'Q = Δ̄·b（命题 2，版本为时钟的 Little 定律）', sub: 'Δ̄ = 平均 staleness（batch 逗留版本数）· b = 生产速率 batch/版本 · Q = 在途+排队 batch 数；压 Δ̄ 要么压 Q（准入/驱逐）要么压 b（限速）', mono: true, titleSize: 12, subSize: 8 });
  nodes.push(q); body.push(q.svg);

  const cards = [
    ['AReaL 准入', 'controller 拒生成请求', '式 (3) cap Q ≤ η+1', '损失：rollout 空闲（被拒）', '轨迹跨版本 segment', 'attn'],
    ['verl V1 驱逐-回填', 'replay buffer', 'threshold 8 · drop/wait', 'evict k → refill k', '损失：被驱逐算力浪费', 'proj'],
    ['fully_async 限速', '生产速率', 'staleness_threshold 0.1', 'MessageQueue 满则丢', '损失：满丢样本', 'data'],
    ['OpenRLHF 队列深度', 'bounded queue', 'async_queue_size 默认 1', '满则阻塞生产者', 'VLLMLock 保批内一致', 'cache'],
  ];
  cards.forEach(([title, l1, l2, l3, l4, role], i) => {
    const x = 36 + i * 162;
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="116" width="150" height="128" rx="12"/></g>`);
    body.push(cap(x + 12, 138, title, { size: 10.5, weight: '650', color: 'var(--ink)' }));
    body.push(cap(x + 12, 160, l1, { size: 8 }));
    body.push(cap(x + 12, 176, l2, { size: 8 }));
    body.push(cap(x + 12, 192, l3, { size: 8 }));
    body.push(cap(x + 12, 208, l4, { size: 8, color: 'var(--seal-deep)' }));
    body.push(cap(x + 12, 230, ['论文 v5 / repo 现名', 'v0.9.1 V1 async', 'v0.9.1（HEAD 迁 recipe）', 'v0.12.0'][i], { size: 7 }));
  });

  const g1 = node({ id: 'g1', x: 36, y: 264, w: 316, h: 52, role: 'attn', title: '命题 3：G = c/b = 0.8（b=1.25, c=1）', sub: '准入空闲 20% = 驱逐浪费 20% —— 超额生产必须被空闲或浪费掉', mono: true, titleSize: 11, subSize: 8 });
  const g2 = node({ id: 'g2', x: 368, y: 264, w: 316, h: 52, role: 'norm', title: '要提 G 得提 c（训练更快）或降 b', sub: '换机制不改 G；选型据损失形态与一致性，不据「哪个吞吐高」', titleSize: 11, subSize: 8 });
  nodes.push(g1, g2); body.push(g1.svg, g2.svg);
  body.push(edge(g1, g2, { nodes, pulse: true, strong: true, dur: 1.3, delay: 0.8, uid: UID, eid: 'g' }));
  body.push(arrowHead(g2.left[0], g2.left[1], 1, 0));

  body.push(cap(36, 344, 'AReaL 准入例（B=64, i=10, η=4）：N_r ≤ 64×15 = 960，已消费 640 → Q ≤ 5 batch = 320 轨迹；Δ̄ = Q/b ≤ 5/1.25 = 4 = η（直接 cap）', { mono: true, size: 9 }));
  body.push(cap(36, 366, 'verl V1 三因并集：staleness drop / DAPO 组过滤 / rollout failure → evict k → refill k；wait 只阻塞；threshold=null 关版本控制', { size: 9 }));
  body.push(cap(36, 384, 'OpenRLHF async 默认仍保批内权重一致（VLLMLock：generation 与 weight broadcast 不在同一引擎重叠）；--train.partial_rollout_enable 才打破', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 402, 'fully_async MessageQueue = CPU-only actor（num_cpus=2）满则丢；step switching 把空闲窗借给生成，回收 G 的空闲损失（4.2）', { size: 9 }));

  return scene(720, 418, body, { label: 'staleness 四机制对照：Q 等于平均 staleness 乘生产速率 b；AReaL 准入在 controller 拒生成 cap Q 小于等于 η 加 1，verl V1 在 buffer 驱逐回填 threshold 8，fully_async 限速生产满则丢，OpenRLHF 队列深度 1 阻塞生产者 VLLMLock 保批内一致；命题 3 守恒 G 等于 c 除以 b 等于 0.8 机制无关，准入空闲两成等于驱逐浪费两成' }).svg();
}

/* ============================================================
 * 4.4 §1（block 0）— RL 数据管线全景：TransferQueue tag→meta / value→storage
 * ============================================================ */
function rlDataPipelinePanorama() {
  const UID = 'c4k';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'RL 数据管线全景（V1 async 口径）：一条轨迹从 prompt 到梯度 —— TransferQueue 控制面/数据面分离', { size: 12, color: 'var(--ink-soft)' }));

  const ds = node({ id: 'ds', x: 36, y: 48, w: 140, h: 44, role: 'data', title: 'prompt dataset', sub: '采样', titleSize: 10.5, subSize: 8 });
  const ro = node({ id: 'ro', x: 36, y: 140, w: 140, h: 56, role: 'attn', title: 'rollout 引擎池', sub: 'Θ = 2×10⁵ tokens/s', titleSize: 11, subSize: 7.5 });
  const rw = node({ id: 'rw', x: 36, y: 252, w: 140, h: 56, role: 'proj', title: 'reward 服务', sub: 'RM GPU/规则 CPU/沙箱 CPU', titleSize: 11, subSize: 7 });
  nodes.push(ds, ro, rw); body.push(ds.svg, ro.svg, rw.svg);

  body.push(zone({ x: 280, y: 120, w: 220, h: 190, label: 'replay buffer · TransferQueue' }));
  const meta = node({ id: 'meta', x: 296, y: 152, w: 188, h: 48, role: 'op', title: 'tag → meta server', sub: 'controller · 字段就绪才可消费', mono: true, titleSize: 10, subSize: 7.5 });
  const stor = node({ id: 'stor', x: 296, y: 228, w: 188, h: 56, role: 'cache', title: 'value → storage units', sub: '分布式 CPU DRAM · 可选 SSD offload', mono: true, titleSize: 9.5, subSize: 7 });
  nodes.push(meta, stor); body.push(meta.svg, stor.svg);

  const tr = node({ id: 'tr', x: 560, y: 140, w: 124, h: 56, role: 'norm', title: 'trainer 训练池', sub: '采就绪 batch', titleSize: 10.5, subSize: 8 });
  nodes.push(tr); body.push(tr.svg);

  body.push(edge(ds, ro, { nodes, portFrom: ds.bottom, portTo: ro.top, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(ro.top[0], ro.top[1], 0, 1));
  body.push(edge(ro, meta, { nodes, portFrom: ro.right, portTo: meta.left, pulse: true, strong: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'traj' }));
  body.push(arrowHead(meta.left[0], meta.left[1], 1, 0));
  body.push(cap(236, 158, '轨迹', { size: 8, anchor: 'middle' }));
  body.push(edge(ro, rw, { nodes, portFrom: ro.bottom, portTo: rw.top, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'resp' }));
  body.push(arrowHead(rw.top[0], rw.top[1], 0, 1));
  body.push(cap(116, 228, 'response', { mono: true, size: 8 }));
  body.push(edge(rw, stor, { nodes, portFrom: rw.right, portTo: stor.left, pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'sc' }));
  body.push(arrowHead(stor.left[0], stor.left[1], 1, 0));
  body.push(cap(236, 258, 'score', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge(stor, tr, { nodes, portFrom: stor.right, portTo: tr.left, pulse: true, strong: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'batch' }));
  body.push(arrowHead(tr.left[0], tr.left[1], 1, 0));
  // 新权重回路（下方 + 左缘走线避免穿卡）
  const nw = 'M 622 196 V 340 H 20 V 168 H 36';
  body.push(`<path class="dia-edge strong" d="${nw}"/>`);
  body.push(pathPulse(nw, { dur: 2.0, delay: 1.5 }));
  body.push(arrowHead(36, 168, 1, 0));
  body.push(cap(360, 334, '新权重 → rollout（4.3 weight sync）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 322, '流式：每条 rollout 完立即算 reward（standalone RM / rule / sandbox）', { size: 7.5 }));

  body.push(cap(36, 372, 'key 三段：{uid}_{session_id}_{index} —— uid=prompt 采样生成 · session_id=GRPO 组 [0,n_grp) · index=组内轨迹序；raw prompt 另存 key uid', { size: 8.5 }));
  body.push(cap(36, 390, 'status 跟踪组采样 pending/running/finished/failure（replay_buffer.py L64）；字段就绪才可消费 = 流式解耦键：rollout 写完 tokens 即下一条', { size: 9 }));
  body.push(cap(36, 408, 'verl 集成（PR#5401）128×H100 多模态后训练端到端 +49.1%；Dressage 32 节点 GLM-5.2 master 数据面峰值内存 −91%（分布形态，非总容量降）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 426, '每任务独立消费历史，同字段多任务互不干扰；SimpleStorage 按行数均衡（不计 payload —— 官方自认局限）；载荷从 GPU 显存逐步外移到分布式 CPU 存储', { size: 9 }));

  return scene(720, 442, body, { label: 'RL 数据管线全景：prompt dataset 采样进 rollout 引擎池，轨迹 tokens logprobs mask 写 TransferQueue 的 tag 到 meta server，response 送 reward 服务打分入 value 到分布式 CPU storage units，trainer 采全字段就绪 batch 训练，新权重经 weight sync 回 rollout；字段就绪才可消费解耦各级，key 三段 uid session index' }).svg();
}

/* ============================================================
 * 4.4 §6（afterHeading）— 数据管线背压吞吐账：三级速率匹配
 * ============================================================ */
function pipelineBackpressure() {
  const UID = 'c4l';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '数据管线背压吞吐账：稳态三级速率匹配 —— 瓶颈 = 最小速率级，扰动使背压向上游传播', { size: 12, color: 'var(--ink-soft)' }));

  const st = [
    ['s0', 'rollout r_roll', 'Θ/T̄_out = 48.83 traj/s', 'attn'],
    ['s1', 'reward r_rew', '11×F_Pρ/f_rm = 49.9 traj/s', 'proj'],
    ['s2', 'trainer r_train', 'B/τ_t = 512/10.486 = 48.83', 'norm'],
  ].map(([id, title, sub, role], i) => {
    const n = node({ id, x: 36 + i * 224, y: 48, w: 200, h: 56, role, title, sub, mono: true, titleSize: 11.5, subSize: 8.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(st[0], st[1], { nodes, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(st[1].left[0], st[1].left[1], 1, 0));
  body.push(edge(st[1], st[2], { nodes, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(st[2].left[0], st[2].left[1], 1, 0));
  body.push(cap(36, 128, 'τ_t = B/r_roll = 10.486 s（教学构造值，未舍入中间值复算 —— 用舍入 10.49 会得 48.81）；r_rew 的 11 卡恰够（§4 sizing）', { size: 9, color: 'var(--seal-deep)' }));

  const mn = node({ id: 'mn', x: 36, y: 148, w: 648, h: 52, role: 'attn', title: '有效吞吐 = min(r_roll, r_rew, r_train) —— 三级匹配，瓶颈不在稳态速率而在扰动', sub: 'rollout surge（长尾完成集中）→ r_roll 瞬时超 r_train → buffer 涨 → 背压传回 rollout（4.3 准入 / 限速 / 队列深度）', titleSize: 11, subSize: 8 });
  nodes.push(mn); body.push(mn.svg);

  body.push(cap(36, 228, '背压传播：buffer 满 → 在途 Q 涨 → staleness Δ̄ = Q/b 涨（4.3 式 2）→ 触发准入拒绝 / 驱逐 / 限速 —— 容量定 Q 上界，Q 上界定 staleness 上界', { size: 9 }));

  const m1 = node({ id: 'm1', x: 36, y: 248, w: 316, h: 52, role: 'cache', title: 'Mem_buf = Q·B·T·b_tok ≈ 1.0 GB', sub: 'η=4 → Q=5 · B=512 · T=32768 · b_tok=12 B（式 2）', mono: true, titleSize: 11, subSize: 8 });
  const m2 = node({ id: 'm2', x: 368, y: 248, w: 316, h: 52, role: 'norm', title: '分布放，别集中', sub: '−91% 是峰值内存形态非总容量；长 CoT 漂移 / 多模态推紧', titleSize: 11.5, subSize: 8 });
  nodes.push(m1, m2); body.push(m1.svg, m2.svg);
  body.push(edge(m1, m2, { nodes, pulse: true, dur: 1.3, delay: 0.9, uid: UID, eid: 'm' }));
  body.push(arrowHead(m2.left[0], m2.left[1], 1, 0));

  body.push(cap(36, 328, 'R_exp = Θ·b_tok = 2×10⁵×12 = 2.4 MB/s（式 1）—— 链路 25 GB/s 利用率 0.0096%；weight sync 7B 每步 14 GB 是 experience 秒级流量的数千倍', { size: 9 }));
  body.push(cap(36, 346, 'b_tok = 12 B（ids 4 + logprobs 4 + mask 1 + 元数据/其他 3）vs 4.2 bytes_tok = 9 B 最小载荷 —— 跨章代入须对齐（R2-7 互注）', { size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 364, '多模态须重算载荷（+49.1% 是多模态口径，勿外推文本结论）；RM sizing（命题 1 prefill-only）：f_rm = 7.855×10¹³ FLOPs', { size: 9 }));
  body.push(cap(36, 382, 'λ_rm = Θ/T̄_out = 48.83（Θ 已含 n_grp=8，不乘组大小）；n_RM ≥ 10.77 → 11 卡；RLVR 规则路径省掉全部 11 卡（CPU 核与验证时间是代价）', { size: 9 }));

  return scene(720, 398, body, { label: '管线背压吞吐账：rollout 产出 48.83 轨迹每秒，reward 11 卡处理 49.9，trainer 消费 512 除以 10.486 秒等于 48.83，三级匹配有效吞吐取最小；扰动使 buffer 涨在途 Q 涨 staleness 涨触发背压；buffer 容量约 1.0 GB 分布放别集中；写速率 2.4 MB/s 链路利用率万分之零点九六' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    replacesBlock: 0,
    title: 'KubeRay 拓扑：submitter→head-svc→head/worker Pods（四 CRD · 资源翻译）',
    svg: kuberayTopology,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    afterHeading: /^## 5\. /,
    title: 'STRICT_PACK 容量约束：b·g ≤ F_gpu = A_gpu − U_used（空闲口径 + 占用反例）',
    svg: strictPackCapacity,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    afterHeading: /^## 7\. /,
    title: 'GCS FT 恢复账：R_gcs = 42 s ≪ worker 600 s（无 FT 整集群重建）',
    svg: gcsFtRecovery,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/02-rl-cluster-architecture',
    replacesBlock: 0,
    title: 'RL 组件拓扑（分离形态）：driver + rollout/train/reward/buffer（CPU 侧）',
    svg: rlComponentTopology,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/02-rl-cluster-architecture',
    afterHeading: /^## 4\. /,
    title: 'colocate vs 分离：异步重叠解除串行空闲（22.79→14.10 h，−38.1%）',
    svg: colocateVsSeparate,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/02-rl-cluster-architecture',
    afterHeading: /^## 5\. /,
    title: 'experience 带宽账：1.8 MB/s ≪ 链路（bytes_tok 9B，瓶颈在聚合与延迟）',
    svg: experienceBandwidth,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/03-weight-sync-async-rl-orchestration',
    replacesBlock: 0,
    title: 'NCCL 广播组：rank0 单发送方 world=13（扩卡不加速 · delta/sharded_nixl 破局）',
    svg: ncclBroadcastGroup,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/03-weight-sync-async-rl-orchestration',
    afterHeading: /^### 3\.2 /,
    title: 'weight sync 失败四环：R_sync ≥ 42.7 s（检测 30.1 s 主导 ≈70%）',
    svg: weightSyncFailureRings,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/03-weight-sync-async-rl-orchestration',
    replacesBlock: 1,
    title: 'AReaL 完全异步四组件：interruptible generation（丢旧 KV 重算前缀）',
    svg: arealAsyncTopology,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/03-weight-sync-async-rl-orchestration',
    afterHeading: /^### 5\.3 /,
    title: 'staleness 四机制对照：Q = Δ̄·b，守恒 G = c/b = 0.8 机制无关',
    svg: stalenessFourMechanisms,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/04-rl-data-pipeline-reward-services',
    replacesBlock: 0,
    title: 'RL 数据管线全景：TransferQueue tag→meta / value→分布式 CPU storage',
    svg: rlDataPipelinePanorama,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/04-rl-data-pipeline-reward-services',
    afterHeading: /^## 6\. /,
    title: '背压吞吐账：三级匹配 48.83/49.9/48.83（τ_t=10.486 s，b_tok=12 B）',
    svg: pipelineBackpressure,
  },
];
