// cluster P4（04-ray-rl-orchestration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。
// census：4.1 block0 KubeRay 拓扑；4.2 block0 RL 组件拓扑；4.3 block0 NCCL 广播组 / block1 AReaL 四组件；
//         4.4 block0 数据管线全景。（4.4 block1 key 字面格式 = code 豁免）
// 签名插入：4.1 §5 STRICT_PACK / §6 autoscaler / §7 GCS FT / §8 Kueue；4.2 §3 放置链 / §4 colocate / §5 experience；
//           4.3 §3.2 失败四环 / §5.2 准入 / §5.3 四机制 / §6 抢占顺序；4.4 §4.2 RM sizing / §5.2 沙箱并发 / §6 背压。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的脉冲（渐变引用页面级固定 id）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/>` +
  `</circle>`;

// 缓动脉冲（spline 配速：端点慢中段快）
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
// 左名/右值双栏卡
const dualCard = (UID, g, x, y, w, h, stroke, name, sub, right, rsub, hot = false) => {
  return gradCard(UID, g, x, y, w, h, stroke) +
    `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>` +
    `<text class="dia-sub dia-mono" x="${x + 16}" y="${y + 40}" font-size="9.5">${sub}</text>` +
    `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="11.5" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${right}</text>` +
    `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9">${rsub}</text>`;
};
const sealBox = (x, y, w, h, text, size = 9.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, color: 'var(--seal-deep)' });
const sunkBox = (x, y, w, h, text, size = 9.5, mono = false) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 3.5, text, { size, mono, weight: mono ? '650' : undefined });

/* ============================================================
 * 4.1 §4（block 0）— KubeRay 拓扑：head/worker Pod + Service
 * ============================================================ */
function kuberayTopology() {
  const UID = 'c4a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['cool2', '#e9edf2', '#d9e1ea'], ['green', '#ecf2ec', '#dfe9df'], ['mid', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'KubeRay 拓扑：每个 Ray 节点就是一个 Pod —— head 与 worker 靠 Service 名字解耦，Pod 重建 IP 变、名字不变', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 46, 'ray job submit --address=', { mono: true, size: 8 }));
  body.push(cap(36, 58, 'http://<name>-head-svc:8265', { mono: true, size: 8 }));
  body.push(gradCard(UID, 'warm', 36, 66, 200, 56, '#cbb98d'));
  body.push(`<text class="dia-title" x="136" y="88" text-anchor="middle" font-size="12.5">RayJob submitter</text>`);
  body.push(`<text class="dia-sub" x="136" y="106" text-anchor="middle" font-size="8.5">K8s Job Pod · 跑 ray job submit</text>`);

  body.push(gradCard(UID, 'cool', 300, 44, 384, 124, '#aebcd2'));
  body.push(cap(316, 66, 'head Pod（num-cpus:"0"，不跑 task/actor）', { size: 9.5, color: 'var(--ink-faint)' }));
  const ports = [
    [316, 110, 'dashboard', ':8265 提交 job 的入口'],
    [440, 110, 'GCS', ':6379 集群元数据'],
    [564, 104, 'client', ':10001 Ray client'],
  ];
  ports.forEach(([x, w, t, s]) => {
    body.push(gradCard(UID, 'cool2', x, 76, w, 44, '#9fb0c6', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="94" text-anchor="middle" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="110" text-anchor="middle" font-size="7.5">${s}</text>`);
  });
  body.push(cap(316, 152, '开 autoscaling 时再注入一个 autoscaler sidecar，head 变两容器', { size: 8.5 }));

  const sub = { right: [236, 94] };
  body.push(edge([236, 94], [316, 98], { pulse: true, dur: 1.3, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(316, 98, 1, 0));

  body.push(gradCard(UID, 'green', 300, 196, 384, 44, '#a9bfa9'));
  body.push(`<text class="dia-title dia-mono" x="492" y="214" text-anchor="middle" font-size="11.5">&lt;name&gt;-head-svc（ClusterIP）</text>`);
  body.push(`<text class="dia-sub" x="492" y="230" text-anchor="middle" font-size="8">Service 名字不变 —— head Pod 可以被重建（§7 GCS FT）</text>`);
  body.push(`<path class="dia-edge strong" d="M 492 168 V 196"/>`);
  body.push(easePulse('M 492 168 V 196', 0.4, 1.0));
  body.push(arrowHead(492, 196, 0, 1));

  body.push(gradCard(UID, 'mid', 36, 268, 648, 104, '#c6c0af'));
  const ws = [0, 1, 2, 3].map((k) => {
    const x = 52 + k * 156;
    body.push(gradCard(UID, 'warm', x, 296, 140, 48, '#cbb98d', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 70}" y="316" text-anchor="middle" font-size="10.5">worker Pod ${k}</text>`);
    body.push(`<text class="dia-sub" x="${x + 70}" y="332" text-anchor="middle" font-size="8">一个 raylet + 8 张 GPU</text>`);
    return [x + 70, 296];
  });
  ws.forEach(([x, y], k) => {
    body.push(edge([492, 240], [x, y], { pulse: true, dur: 1.1, delay: 0.8 + k * 0.25, uid: UID, eid: `w${k}` }));
    body.push(arrowHead(x, y, 0, 1));
  });
  body.push(cap(52, 362, 'worker Pods（每 Pod = 一个 Ray 节点）', { size: 8.5 }));
  body.push(cap(360, 388, 'worker 用 ray start --address=<head-svc>:6379 连 head，不直连 Pod IP', { mono: true, size: 8.5, anchor: 'middle' }));

  const crd = [['RayCluster', '管全部 Pod'], ['RayJob', '集群 + 一个 job'], ['RayService', 'Serve 部署图'], ['RayCronJob', '按周期建 RayJob']];
  crd.forEach(([t, s], i) => {
    const x = 36 + i * 168;
    body.push(gradCard(UID, 'cool2', x, 400, 156, 36, '#9fb0c6', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 78}" y="415" text-anchor="middle" font-size="10">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 78}" y="429" text-anchor="middle" font-size="7.5">${s}</text>`);
  });
  body.push(cap(36, 448, '官方 prose 写「3 CRDs」但列表实为四项，以列表为准', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(sunkBox(36, 456, 648, 26, '资源翻译：Pod 的 nvidia.com/gpu:8 → 该 Ray 节点 num-gpus=8；K8S 管 Pod 拿几张卡，Ray 管卡内怎么放 actor（分数精度 0.0001）', 9.5));
  body.push(sealBox(36, 490, 648, 26, '坑：spec backoffLimit 默认 0（失败重建集群）vs submitterConfig 默认 2（提交重试），两级勿混；suspend 是 Kueue 的抓手（§8）', 9.5));

  return scene(720, 528, body, { label: 'KubeRay 拓扑：RayJob submitter 经 head-svc 8265 提交 job，head Pod 跑 GCS 6379 dashboard 8265 client 10001 与 autoscaler sidecar，worker Pods 经 head-svc ClusterIP 名字 ray start 连 head，每 Pod 一个 raylet 加 8 GPU；四 CRD 与资源翻译' }).svg();
}

/* ============================================================
 * 4.1 §5（afterHeading）— STRICT_PACK 容量约束：空闲数 F_gpu
 * ============================================================ */
function strictPackCapacity() {
  const UID = 'c4b';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'STRICT_PACK 能不能建，看节点还剩几张空卡：b·g ≤ F_gpu = A_gpu − U_used（命题 1），不是看总卡数', { size: 12, color: 'var(--ink-soft)' }));

  // 左：空节点
  body.push(gradCard(UID, 'ok', 36, 48, 316, 180, '#a9bfa9'));
  body.push(cap(52, 70, '空节点：没人占卡，空闲 = 总数 = 8', { size: 9.5, color: 'var(--ink-faint)' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 52 + c * 72, y = 80 + r * 38;
    body.push(gradCard(UID, 'warm', x, y, 64, 30, '#cbb98d', 6));
    body.push(cap(x + 32, y + 19, `GPU${k}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(52, 176, 'b=8, g=1 → 8×1 = 8 ≤ 8 ✓ 一个 PG 恰好占满一节点', { mono: true, size: 9 }));
  body.push(cap(52, 192, 'verl：每节点一个 STRICT_PACK PG · 按 node IP 排序', { size: 8.5 }));
  body.push(cap(52, 212, 'b=16, g=1 → 16 > 8 ✗ 建不出（硬约束不许跨节点）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  // 右：占用节点反例
  body.push(gradCard(UID, 'bad', 368, 48, 316, 180, '#cf9d92'));
  body.push(cap(384, 70, '占用节点：总数 8 但已被占 6，只剩 2 张空卡', { size: 9.5, color: 'var(--seal-deep)' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 384 + c * 72, y = 80 + r * 38;
    const used = k < 6;
    body.push(gradCard(UID, used ? 'seal' : 'warm', x, y, 64, 30, used ? '#a83228' : '#cbb98d', 6));
    body.push(cap(x + 32, y + 19, used ? '已占' : `GPU${k}`, { mono: true, size: 8, anchor: 'middle', color: used ? 'var(--paper-raised)' : undefined }));
  }
  body.push(cap(384, 176, 'F_gpu = 8 − 6 = 2；b=8, g=1 → 8 > 2 → PG 一直 pending', { mono: true, size: 9 }));
  body.push(cap(384, 192, '8 ≤ 总数 8 看似满足 —— 用总卡数判会误判能建', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 212, '已预留的卡不能再给新 PG；一个 bundle 放不下整组都不预留', { size: 8.5 }));

  body.push(gradCard(UID, 'cool', 36, 248, 316, 52, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="196" y="270" text-anchor="middle" font-size="11.5">b·g ≤ F_gpu（式 1，充要条件）</text>`);
  body.push(`<text class="dia-sub" x="196" y="288" text-anchor="middle" font-size="8">原子创建：一个 bundle 放不下 → 整 PG 不预留任何资源</text>`);
  body.push(gradCard(UID, 'warm', 368, 248, 316, 52, '#cbb98d'));
  body.push(`<text class="dia-title" x="526" y="270" text-anchor="middle" font-size="10.5">改 PACK（软，默认）→ 16 bundle 散到 2 节点</text>`);
  body.push(`<text class="dia-sub" x="526" y="288" text-anchor="middle" font-size="8">OpenRLHF：整角色组一个 PACK PG（launcher.py L251）</text>`);
  body.push(edge([352, 274], [368, 274], { pulse: true, dur: 1.3, delay: 0.6, uid: UID, eid: 'f' }));
  body.push(arrowHead(368, 274, 1, 0));

  const pol = [
    ['STRICT_PACK', '硬 · 全 bundle 单节点', 'bad'],
    ['PACK', '软 · 尽量单节点（默认）', 'warm'],
    ['SPREAD', '软 · 尽量各占一节点', 'cool'],
    ['STRICT_SPREAD', '硬 · 每 bundle 独立节点', 'ok'],
  ];
  pol.forEach(([t, s, g], i) => {
    const x = 36 + i * 168;
    body.push(gradCard(UID, g, x, 320, 156, 44, g === 'bad' ? '#cf9d92' : g === 'warm' ? '#cbb98d' : g === 'cool' ? '#aebcd2' : '#a9bfa9', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 78}" y="338" text-anchor="middle" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 78}" y="354" text-anchor="middle" font-size="7.5">${s}</text>`);
  });

  body.push(cap(36, 392, 'bundle 的顺序不等于物理 GPU 的顺序（docs Note：相邻 bundle 未必落在相邻物理卡）—— 亲和要靠拓扑标签或框架自己排', { size: 9.5 }));
  body.push(cap(36, 410, '多节点 GPU 域用 topology_strategy（alpha）：按 ray.io/gpu-domain 标签把候选节点分组，组内再套节点级策略（默认 PACK）', { size: 9.5 }));
  body.push(cap(36, 428, 'K8S 经 Downward API 把 nvidia.com/gpu.clique 节点标签（NVLink 域标识）注入成 ray.io/gpu-domain；标签级目前只支持 STRICT_PACK', { size: 9.5 }));
  body.push(sealBox(36, 444, 648, 26, 'verl 每节点一 PG 隐含「该节点 GPU 没被别的池预留」（ResourcePoolManager 池间互斥，4.2 §3）；这就是 2.1 gang 不变式在 Ray 层的对应', 9.5));

  return scene(720, 482, body, { label: 'STRICT_PACK 容量约束：空节点 8 bundle 乘 1 GPU 恰好占满 8 卡可建，16 bundle 超 8 建不出须改 PACK 散两节点；占用节点总数 8 已占 6 空闲只有 2，用总卡数判会误判，命题 1 判据用空闲数 F_gpu 等于 A_gpu 减 U_used；四策略硬软对照' }).svg();
}

/* ============================================================
 * 4.1 §6（afterHeading）— autoscaler 伸缩决策：需求折 Pod 再截断
 * ============================================================ */
function autoscalerDecision() {
  const UID = 'c4m';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['mid', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, 'autoscaler 加几个 worker Pod：把 pending 的卡数折成 Pod 数、加上现有 replicas、再截到上下限（式 2）', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    [36, 150, 'pending 需求 D', '排队要多少张卡'],
    [222, 150, '⌈D / g_pod⌉', '每 Pod 8 卡，向上取整'],
    [408, 130, 'r + 新增', '叠上当前 replicas'],
    [574, 110, '截到 bounds', 'min/maxReplicas'],
  ];
  chain.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, i === 3 ? 'seal' : 'warm', x, 48, w, 56, i === 3 ? '#a83228' : '#cbb98d'));
    body.push(`<text class="dia-title${i === 1 ? ' dia-mono' : ''}" x="${x + w / 2}" y="70" text-anchor="middle" font-size="11.5"${i === 3 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="88" text-anchor="middle" font-size="8"${i === 3 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${s}</text>`);
    if (i < 3) {
      body.push(edge([x + w, 76], [chain[i + 1][0], 76], { pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `c${i}` }));
      body.push(arrowHead(chain[i + 1][0], 76, 1, 0));
    }
  });

  body.push(cap(36, 128, '它读的是逻辑资源需求（@ray.remote 声明 + ray status 的 pending），不是 nvidia-smi 的物理利用率', { size: 9.5 }));

  // 两个算例：D=16 → 2；D=100 → 截到 10
  body.push(cap(36, 158, '代入本章算例（g_pod=8、r=0、bounds [0,10]）：', { size: 10 }));
  const ex = [
    ['D = 16', 2, 'r* = 2', '⌈16/8⌉ = 2，加 2 个 Pod（16 卡），未触上限', false],
    ['D = 100', 10, 'r* = 10', '⌈100/8⌉ = 13 但 maxReplicas=10 截断（80 卡），余 20 卡仍排队', true],
  ];
  ex.forEach(([lab, v, val, note, hot], i) => {
    const y = 172 + i * 44;
    body.push(cap(150, y + 14, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.3).toFixed(2)}" x="160" y="${y}" width="${v * 26}" height="18" rx="4" fill="${hot ? 'url(#' + UID + '-seal)' : 'url(#' + UID + '-warm)'}"/>`);
    body.push(cap(160 + v * 26 + 8, y + 14, val, { mono: true, size: 9.5, weight: '650', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(160, y + 32, note, { size: 8.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });
  body.push(cap(36, 262, 'maxReplicas 是硬上限：超出的需求排队等，不会无限扩节点', { size: 9.5, color: 'var(--seal-deep)' }));

  // 三层 autoscaling
  const lvl = [['Ray actor/task 级', 'Serve 按请求量调 replica'], ['Ray node 级', 'Autoscaler 改 replicas，operator 建 Pod'], ['K8S node 级', 'K8S Autoscaler 扩节点，须自行配置']];
  lvl.forEach(([t, s], i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, 'cool', x, 280, 200, 48, '#aebcd2', 8));
    body.push(`<text class="dia-title" x="${x + 100}" y="300" text-anchor="middle" font-size="10.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 100}" y="316" text-anchor="middle" font-size="7.5">${s}</text>`);
  });
  body.push(cap(36, 348, 'K8S-aware 的含义：Ray 层只做决策（改 RayCluster CR 的 replicas），建/删 Pod 的执行交给 KubeRay operator', { size: 9.5 }));
  body.push(cap(36, 366, 'upscalingMode：Conservative 限速（pending Pod ≤ 已连接 Pod）/ Default 不限速 / Aggressive 是 Default 别名；idleTimeoutSeconds 默认 60 控缩容', { size: 9 }));
  body.push(sealBox(36, 382, 648, 26, '坑：按物理 GPU 利用率预期伸缩会落空 —— 逻辑需求为 0 但物理占用高时不动；要按物理指标伸缩另接 K8S HPA/KEDA（cluster 5.2）', 9.5));

  return scene(720, 420, body, { label: 'autoscaler 伸缩决策：pending 卡数除以每 Pod 8 卡向上取整、加当前 replicas、截到 min/maxReplicas；D=16 得 2 个 Pod，D=100 被 maxReplicas=10 截断余 20 卡排队；读逻辑需求非物理利用率；三层 autoscaling 分工' }).svg();
}

/* ============================================================
 * 4.1 §7（afterHeading）— GCS FT：head 故障恢复时间
 * ============================================================ */
function gcsFtRecovery() {
  const UID = 'c4c';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, 'GCS FT 把「head 一死整集群陪葬」降为「几十秒 head 恢复」—— 前提是 worker 愿意等（超时 600 s > 恢复时间）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'bad', 36, 44, 648, 100, '#cf9d92'));
  body.push(cap(52, 66, '没开 GCS FT：元数据全在内存，GCS 死则整集群死（fate-sharing）', { size: 9.5, color: 'var(--seal-deep)' }));
  const bad = ['GCS 进程死', 'head 60 s 后死', 'head 重启', 'worker 重连', '被当陌生 worker 终止'];
  bad.forEach((t, i) => {
    // 卡宽 104 + 间距 128 → 间隙 24px：容得下 pulse（直径 8.4）与箭头（7px），不挤叠
    const x = 52 + i * 128;
    body.push(gradCard(UID, i === 4 ? 'seal' : 'bad', x, 76, 104, 44, i === 4 ? '#a83228' : '#cf9d92', 8));
    body.push(`<text class="dia-title" x="${x + 52}" y="${i === 4 ? 94 : 94}" text-anchor="middle" font-size="9"${i === 4 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${t}</text>`);
    if (i === 4) body.push(`<text class="dia-sub" x="${x + 52}" y="110" text-anchor="middle" font-size="7" style="fill:var(--paper-raised)" fill="var(--paper-raised)">集群状态已丢</text>`);
    if (i < 4) {
      body.push(edge([x + 104, 98], [x + 128, 98], { pulse: true, dur: 0.9, delay: i * 0.3, uid: UID, eid: `b${i}` }));
      body.push(arrowHead(x + 128, 98, 1, 0));
    }
  });
  body.push(cap(52, 134, '状态丢失 → worker 全终止 → 作业只能从 checkpoint 重建（分钟级，见 3.3）', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'ok', 36, 160, 648, 106, '#a9bfa9'));
  body.push(cap(52, 182, '开了 GCS FT（Redis）：状态存到高可用 Redis，head 重启取回元数据，worker 重连后不被终止', { size: 9.5 }));
  const good = [[52, 140, 'GCS 状态写 Redis', '平时持久化'], [232, 120, 'head 重启', 'GCS 进程恢复'], [392, 140, '从 Redis 取回', '全部元数据'], [572, 100, 'worker 重连', '不被终止']];
  good.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, 'ok', x, 192, w, 44, '#a9bfa9', 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="210" text-anchor="middle" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="226" text-anchor="middle" font-size="7.5">${s}</text>`);
    if (i < 3) {
      body.push(edge([x + w, 214], [good[i + 1][0], 214], { pulse: true, dur: 1.0, delay: 0.4 + i * 0.35, uid: UID, eid: `g${i}` }));
      body.push(arrowHead(good[i + 1][0], 214, 1, 0));
    }
  });
  body.push(cap(52, 252, 'KubeRay 给 worker 注入超时 600 s、head 用默认 60 s —— worker 必须比 head 能等，否则 head 没好 worker 先退', { size: 8.5 }));

  body.push(cap(36, 292, '恢复时间 = 检测 + head 重启 + 重载 + 重连（式 3，教学分解）', { size: 10 }));
  const seg = [[5, 'warm', '检测 5'], [30, 'cool', 'head 重启 30'], [5, 'warm', '重载 5'], [2, 'ok', '重连 2']];
  let sx = 36;
  seg.forEach(([w, g, lab], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${sx}" y="300" width="${w * 8}" height="18" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(sx + w * 4, 332, lab, { mono: true, size: 8, anchor: 'middle' }));
    sx += w * 8 + 3;
  });
  body.push(cap(400, 312, '5 + 30 + 5 + 2 = 42 s ≪ 600 s（worker 等得起）', { mono: true, size: 9.5, weight: '650' }));

  body.push(cap(36, 352, 'RocksDB 后端（alpha）：免 Redis，状态写 head 挂的 PVC，重调度后重 attach 同一卷从盘读回；单写者须 ReadWriteOnce + 单 head', { size: 9 }));
  body.push(cap(36, 370, '卷按吞吐而非仅容量 sizing（GCS 每写都 sync 到盘，卷太小拖慢写）；Redis 清理 v1.1.0+ 改 best-effort', { size: 9 }));
  body.push(sealBox(36, 386, 648, 26, '官方只推荐 RayService 用 GCS FT；其他负载「不推荐、兼容性不保证」—— RL 训练作业要开须自行验证，不是开箱即用的容错承诺', 9.5));

  return scene(720, 424, body, { label: 'GCS FT 对照：无容错时 GCS 死 head 60 秒后死，重启后 worker 被当陌生 worker 终止整集群重建；有 Redis 容错时 head 重启取回元数据 worker 不终止，恢复 5 加 30 加 5 加 2 等于 42 秒远小于 worker 600 秒超时；RocksDB alpha 单写者' }).svg();
}

/* ============================================================
 * 4.1 §8（afterHeading）— Kueue 两层 gang：配额准入 + 原子预留
 * ============================================================ */
function kueueTwoLayerGang() {
  const UID = 'c4n';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '两层 gang 各管一段：Kueue 决定「整集群要不要起」（配额），Ray PG 决定「actor 放哪」（原子预留）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(dualCard(UID, 'cool', 36, 48, 648, 56, '#aebcd2', 'Kueue（K8S 层）', '单元 = 整 RayJob 的 Pod 组', '防占而不用', '配额不够就 suspend，不部分扩节点'));
  body.push(dualCard(UID, 'warm', 36, 120, 648, 56, '#cbb98d', 'Ray PG（Ray 层）', '单元 = bundle 组', '防起不齐', '一个 bundle 放不下整组不预留（式 1）'));
  body.push(`<path class="dia-edge strong" d="M 360 104 V 120"/>`);
  body.push(easePulse('M 360 104 V 120', 0.3, 1.0));
  body.push(arrowHead(360, 120, 0, 1));
  body.push(cap(372, 116, '准入后才建 Pod', { size: 8.5 }));

  // suspend → ProvisioningRequest → 容量满足 → admit 序列
  const seq = [[36, 150, 'GPU 不足', 'Kueue suspend RayJob'], [222, 150, '建 ProvisioningRequest', '声明要多少 GPU'], [408, 130, 'node autoscaler 加节点', '容量满足才扩'], [574, 110, 'admit → 建 Pod', '作业开始']];
  seq.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, i === 0 ? 'seal' : 'ok', x, 196, w, 52, i === 0 ? '#a83228' : '#a9bfa9', 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="216" text-anchor="middle" font-size="9.5"${i === 0 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="234" text-anchor="middle" font-size="7.5"${i === 0 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${s}</text>`);
    if (i < 3) {
      body.push(edge([x + w, 222], [seq[i + 1][0], 222], { pulse: true, dur: 1.0, delay: 0.4 + i * 0.3, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(seq[i + 1][0], 222, 1, 0));
    }
  });
  body.push(cap(36, 268, 'GPU 一直不足就一直 suspend，node autoscaler 也不部分扩节点 —— 避免「占着配额却跑不起来」', { size: 9.5 }));

  body.push(cap(36, 296, '完整准入链：Kueue 配额准入（整集群资源）→ KubeRay 建 Pod → Ray PG 原子预留（角色放置）→ actor 起跑（4.2）', { size: 9.5 }));
  body.push(cap(36, 314, 'RayJob 的 suspend 字段是 Kueue 的抓手：Kueue 靠改写它调度，用 Kueue 时不要手动改（§3）', { size: 9.5 }));
  body.push(sealBox(36, 330, 648, 26, '只有 Kueue 没有 PG：集群起了但放置碎片；只有 PG 没有 Kueue：占着配额跑不起来。两层各管一段，all-or-nothing 才完整', 9.5));

  return scene(720, 382, body, { label: 'Kueue 两层 gang：Kueue 在 K8S 层准入整 RayJob 的 Pod 组防占而不用，Ray PG 在 Ray 层原子预留 bundle 防起不齐；GPU 不足 suspend 建 ProvisioningRequest 容量满足才 admit 建 Pod；suspend 字段是 Kueue 抓手' }).svg();
}

/* ============================================================
 * 4.2 §2（block 0）— RL 集群组件拓扑（分离部署形态）
 * ============================================================ */
function rlComponentTopology() {
  const UID = 'c4d';
  const body = [];
  body.push(gradDefs(UID, [['op', '#f4f0e3', '#ece4d0'], ['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#eef1f4', '#e2e7ec'], ['data', '#e9edf2', '#d9e1ea'], ['cache', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'RL 集群四类组件（分离部署形态）：都作为 Ray actor 组或独立服务存在 —— buffer 一律放 CPU 侧', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'op', 250, 48, 220, 44, '#c6c0af'));
  body.push(`<text class="dia-title" x="360" y="66" text-anchor="middle" font-size="10.5">single-controller（driver）</text>`);
  body.push(`<text class="dia-sub" x="360" y="82" text-anchor="middle" font-size="7.5">不占 GPU · 只发 dispatch/collect 控制消息</text>`);

  const comp = [
    [36, 140, 'attn', '#cf9d92', 'rollout pool', 'vLLM×m · 独立卡池'],
    [484, 140, 'proj', '#aebcd2', 'train pool', 'Megatron / FSDP'],
    [36, 280, 'data', '#9fb0c6', 'reward service', 'RM / 规则 / 沙箱 HTTP'],
    [484, 280, 'cache', '#cbb98d', 'replay buffer', 'CPU 存储 / Ray actor'],
  ];
  comp.forEach(([x, y, g, st, t, s]) => {
    body.push(gradCard(UID, g, x, y, 200, 64, st));
    body.push(`<text class="dia-title" x="${x + 100}" y="${y + 26}" text-anchor="middle" font-size="12">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 100}" y="${y + 46}" text-anchor="middle" font-size="8.5">${s}</text>`);
  });

  // 控制面（driver → 四组件，虚线）
  body.push(edge([300, 92], [136, 140], { dash: true, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'c0' }));
  body.push(arrowHead(136, 140, 0, 1));
  body.push(edge([420, 92], [584, 140], { dash: true, pulse: true, dur: 1.1, delay: 0.2, uid: UID, eid: 'c1' }));
  body.push(arrowHead(584, 140, 0, 1));
  const cl = 'M 250 70 H 20 V 312 H 36';
  body.push(`<path class="dia-edge dash" d="${cl}"/>`);
  body.push(pathPulse(cl, { dur: 1.6, delay: 0.4 }));
  body.push(arrowHead(36, 312, 1, 0));
  const cr = 'M 470 70 H 700 V 312 H 684';
  body.push(`<path class="dia-edge dash" d="${cr}"/>`);
  body.push(pathPulse(cr, { dur: 1.6, delay: 0.6 }));
  body.push(arrowHead(684, 312, -1, 0));

  // 数据面
  body.push(edge([484, 172], [236, 172], { pulse: true, strong: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'w' }));
  body.push(arrowHead(236, 172, -1, 0));
  body.push(cap(360, 160, '新权重 train→rollout（编排见 4.3）', { size: 8.5, anchor: 'middle' }));
  body.push(edge([136, 204], [136, 280], { pulse: true, dur: 1.1, delay: 1.0, uid: UID, eid: 'resp' }));
  body.push(arrowHead(136, 280, 0, 1));
  body.push(cap(146, 246, 'response', { mono: true, size: 8.5 }));
  body.push(edge([160, 204], [484, 300], { pulse: true, strong: true, dur: 1.5, delay: 1.2, uid: UID, eid: 'exp' }));
  body.push(arrowHead(484, 300, 1, 0));
  body.push(cap(300, 240, 'experience（tokens+logprobs+mask）', { size: 8.5, anchor: 'middle' }));
  body.push(edge([236, 312], [484, 324], { pulse: true, dur: 1.2, delay: 1.5, uid: UID, eid: 'sc' }));
  body.push(arrowHead(484, 324, 1, 0));
  body.push(cap(360, 306, 'score', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(edge([584, 280], [584, 204], { pulse: true, dur: 1.1, delay: 1.8, uid: UID, eid: 'samp' }));
  body.push(arrowHead(584, 204, 0, -1));
  body.push(cap(594, 246, '采就绪 batch', { size: 8.5 }));

  body.push(cap(36, 372, '正例：verl V1 separate_async —— rollout 独立 standalone 池、train 放 trainer 节点、reward 可独立池、buffer 走 TransferQueue', { size: 9.5 }));
  body.push(sealBox(36, 388, 648, 26, '边界反例：把 replay buffer 放 GPU 显存 —— experience 是 CPU 侧数据，占显存会挤掉 KV cache 与训练状态，所以 buffer 一律 CPU 侧', 9.5));
  body.push(cap(36, 430, 'verl 放置：RayResourcePool + ray.util.placement_group（无 RayPlacementGroup 类）；每节点一 STRICT_PACK PG，bundle {CPU:3, GPU:1}', { size: 9 }));
  body.push(cap(36, 448, 'WorkerDict 把一个 actor 内实例化全部角色类省冗余 CUDA context；OpenRLHF 对照：整组 PACK（软）+ 分数 GPU 0.25（四角色共一卡）', { size: 9 }));

  return scene(720, 464, body, { label: 'RL 集群组件拓扑分离形态：single-controller driver 不占 GPU 经 dispatch collect 控制 rollout pool train pool reward service replay buffer 四组件；数据面新权重 train 到 rollout，experience 与 score 入 buffer，buffer 采就绪 batch 供 train；buffer 一律 CPU 侧' }).svg();
}

/* ============================================================
 * 4.2 §3（afterHeading）— verl 放置链：ResourcePool→PG→bundle→actor
 * ============================================================ */
function verlPlacementChain() {
  const UID = 'c4o';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['mid', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'verl 把「角色→资源池→物理卡」落到 Ray：RayResourcePool 管映射，ray.util.placement_group 管预留', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    [36, 150, 'RayResourcePool', 'process_on_nodes 每节点进程数'],
    [222, 150, 'get_placement_groups', 'STRICT_PACK · 每节点一 PG'],
    [408, 130, 'ResourcePoolManager', 'Role→pool 映射 · 总量检查'],
    [574, 110, 'actor 落 bundle', 'bundle_idx 指定槽位'],
  ];
  steps.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, i === 1 ? 'warm' : 'cool', x, 48, w, 56, i === 1 ? '#cbb98d' : '#aebcd2'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="70" text-anchor="middle" font-size="9.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="88" text-anchor="middle" font-size="7.5">${s}</text>`);
    if (i < 3) {
      body.push(edge([x + w, 76], [steps[i + 1][0], 76], { pulse: true, dur: 1.0, delay: i * 0.3, uid: UID, eid: `p${i}` }));
      body.push(arrowHead(steps[i + 1][0], 76, 1, 0));
    }
  });
  body.push(cap(36, 128, 'file:line pin v0.9.1：base.py L113 / L131 / L185 / L369；按 node IP 排序 PG，master_addr 取 bundle 0 → rank 与节点拓扑对齐', { size: 9 }));

  // bundle 语义卡
  body.push(gradCard(UID, 'mid', 36, 148, 316, 84, '#c6c0af'));
  body.push(cap(52, 170, '一个 bundle = {"CPU":3, "GPU":1}', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(52, 190, 'GPU:1 是 Ray 逻辑资源（一张卡）', { size: 9 }));
  body.push(cap(52, 206, 'CPU:3 = 这张卡上最多共驻 3 个角色进程', { size: 9 }));
  body.push(cap(52, 222, '共驻进程各占一个 CPU 槽、共享这张 GPU', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'warm', 368, 148, 316, 84, '#cbb98d'));
  body.push(cap(384, 170, 'WorkerDict：共卡时合并进程', { size: 10.5, weight: '650' }));
  body.push(cap(384, 190, '一个 Ray actor 内实例化全部角色类', { size: 9 }));
  body.push(cap(384, 206, '省掉同卡多份冗余 CUDA/distributed context', { size: 9 }));
  body.push(cap(384, 222, 'spawn 再按角色前缀拆出逻辑子组', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 262, '对照 OpenRLHF（launcher.py L240/L251）：整角色组一个 PACK PG（软，允许跨节点散开）+ 分数 GPU num_gpus_per_actor=0.25', { size: 9.5 }));
  body.push(cap(36, 280, '两框架默认策略不同：verl STRICT_PACK 硬保节点内 locality，OpenRLHF PACK 软允许散开 —— 建出的拓扑不一样（4.1 §5）', { size: 9.5 }));
  body.push(sealBox(36, 296, 648, 26, '坑：verl v0.9.1 全树没有 RayPlacementGroup 类 —— 放置原语以 single_controller/ray/base.py 的 RayResourcePool/get_placement_groups 为准', 9.5));
  body.push(cap(36, 340, 'rollout 最后 init：共卡下 KV 池估计依赖训练侧先占住显存，推理引擎再估剩余，避免高估（ray_trainer 页注释）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 356, body, { label: 'verl 放置链：RayResourcePool 管进程到 bundle 映射，get_placement_groups 每节点一个 STRICT_PACK PG，ResourcePoolManager 做 Role 到 pool 映射与总量检查，actor 按 bundle_idx 落槽；bundle CPU3 GPU1 语义与 WorkerDict 进程合并；对照 OpenRLHF 整组 PACK 加分数 GPU' }).svg();
}

/* ============================================================
 * 4.2 §4（afterHeading）— colocate vs 分离：异步重叠解除串行空闲
 * ============================================================ */
function colocateVsSeparate() {
  const UID = 'c4e';
  const body = [];
  body.push(gradDefs(UID, [['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, '共卡还是分卡：异步重叠让两池同时满载，决策变量从「切换/同步开销比」移到「staleness 容忍 + 卡数预算」', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'attn', 36, 48, 316, 150, '#cf9d92'));
  body.push(cap(52, 70, 'sync colocate（hybrid engine，默认）', { size: 10, weight: '650' }));
  body.push(gradCard(UID, 'attn', 52, 84, 284, 48, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="194" y="104" text-anchor="middle" font-size="11">actor + rollout 同卡时分</text>`);
  body.push(`<text class="dia-sub" x="194" y="122" text-anchor="middle" font-size="8">sleep/wake 切换 · naive 后端（3D-HybridEngine）</text>`);
  body.push(cap(52, 156, '省卡（高分配复用）但付切换 s 与串行', { size: 8.5 }));
  body.push(cap(52, 172, '同步分离：两池交替空闲，max(T_r,T_t)+r', { size: 8.5 }));

  body.push(gradCard(UID, 'ok', 368, 48, 316, 150, '#a9bfa9'));
  body.push(cap(384, 70, 'separate_async（独立池 + 重叠满载）', { size: 10, weight: '650' }));
  body.push(gradCard(UID, 'proj', 384, 84, 130, 48, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="449" y="104" text-anchor="middle" font-size="11">rollout 池</text>`);
  body.push(`<text class="dia-sub" x="449" y="122" text-anchor="middle" font-size="8">持续超前生产</text>`);
  body.push(gradCard(UID, 'ok', 538, 84, 130, 48, '#a9bfa9', 8));
  body.push(`<text class="dia-title" x="603" y="104" text-anchor="middle" font-size="11">train 池</text>`);
  body.push(`<text class="dia-sub" x="603" y="122" text-anchor="middle" font-size="8">从 buffer 取样本</text>`);
  body.push(edge([514, 108], [538, 108], { pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'ov' }));
  body.push(arrowHead(538, 108, 1, 0));
  body.push(cap(384, 156, '两池重叠满载，迭代时间由训练相主导（命题 1）', { size: 8.5 }));
  body.push(cap(384, 172, '付跨集群广播 r · staleness 在预算内', { size: 8.5 }));

  body.push(gradCard(UID, 'ok', 36, 218, 648, 52, '#a9bfa9'));
  body.push(`<text class="dia-title" x="360" y="240" text-anchor="middle" font-size="11">命题 1：稳态产出 ≥ 消费 且 staleness 在预算内 → 训练卡不再等 rollout</text>`);
  body.push(`<text class="dia-sub" x="360" y="258" text-anchor="middle" font-size="8">迭代时间由训练相主导，而非同步 max(T_r,T_t)+r；权重同步每 parameter_sync_step 一次摊薄</text>`);

  body.push(cap(36, 296, 'verl V1 官方基准（4 节点 Qwen3.5-35B-A3B · 150 步）：', { size: 9.5 }));
  const bench = [
    ['sync', 22.79, 'warm', '22.79 h'],
    ['colocate_async', 14.72, 'proj', '14.72 h（−35.4%）'],
    ['separate_async', 14.10, 'seal', '14.10 h（−38.1%）'],
  ];
  bench.forEach(([lab, v, g, note], i) => {
    const y = 306 + i * 28;
    body.push(cap(190, y + 14, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.4).toFixed(2)}" x="200" y="${y}" width="${(v * 14).toFixed(0)}" height="18" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(200 + v * 14 + 8, y + 14, note, { mono: true, size: 9, color: g === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(cap(36, 402, 'separate_async ≈ colocate_async（14.10 vs 14.72 h）—— 收益主要来自异步重叠而非分卡本身', { size: 9 }));
  body.push(sealBox(36, 418, 648, 26, '坑：2r<s 判据只管平衡同步；异步下训练卡不空闲、max 串行前提不成立，判据失效 —— 异步看 staleness 与卡数预算', 9.5));
  body.push(cap(36, 460, '决策：卡数紧·模型小·严格 on-policy → sync colocate；卡数够·长 CoT 长尾重·容忍 staleness → separate_async；中间 → colocate_async', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 476, body, { label: 'colocate 与分离对照：sync colocate 同卡时分省卡但付切换与串行，separate_async 独立池重叠满载迭代由训练相主导；命题 1 异步重叠解除串行空闲，官方基准 sync 22.79 小时 colocate_async 14.72 小时 separate_async 14.10 小时，收益来自重叠而非分卡；2r 小于 s 只管平衡同步' }).svg();
}

/* ============================================================
 * 4.2 §5（afterHeading）— experience 带宽：1.8 MB/s ≪ 链路
 * ============================================================ */
function experienceBandwidth() {
  const UID = 'c4f';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['cool', '#eef1f4', '#e2e7ec'], ['attn', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'experience 搬运带宽：1.8 MB/s 比最慢链路还低约 4 个数量级 —— 文本 RL 数据面根本不是带宽瓶颈', { size: 12, color: 'var(--ink-soft)' }));

  const chain = [
    [36, 150, '512×8×4096', '= 1.678×10⁷ tokens/轮'],
    [222, 150, '× 每 token 9 B', 'ids 4 + logprobs 4 + mask 1'],
    [408, 130, '≈ 151 MB', '每轮 experience 体积'],
    [574, 110, '÷ 83.9 s', '≈ 1.8 MB/s'],
  ];
  chain.forEach(([x, w, t, s], i) => {
    body.push(gradCard(UID, i === 3 ? 'seal' : 'warm', x, 48, w, 56, i === 3 ? '#a83228' : '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="70" text-anchor="middle" font-size="11.5"${i === 3 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="88" text-anchor="middle" font-size="7.5"${i === 3 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${s}</text>`);
    if (i < 3) {
      body.push(edge([x + w, 76], [chain[i + 1][0], 76], { pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `c${i}` }));
      body.push(arrowHead(chain[i + 1][0], 76, 1, 0));
    }
  });
  body.push(cap(36, 128, 'BW_exp = n_prompt·G·L̄_out·bytes_tok / T_iter（式 1，T_iter ≈ T_roll = 83.9 s）', { mono: true, size: 9 }));

  body.push(cap(36, 158, '对照链路（HybridFlow 测试床；条长为 log₁₀ 刻度示意）：', { size: 9.5 }));
  const links = [
    ['节点内 NVLink', 5.78, 'cool', '600 GB/s = 6×10⁵ MB/s'],
    ['节点间', 4.40, 'cool', '25 GB/s = 2.5×10⁴ MB/s'],
    ['experience', 0.26, 'seal', '1.8 MB/s'],
  ];
  links.forEach(([lab, lv, g, note], i) => {
    const y = 168 + i * 28;
    body.push(cap(190, y + 14, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.6 + i * 0.4).toFixed(2)}" x="200" y="${y}" width="${Math.max(4, lv * 66).toFixed(0)}" height="18" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(200 + Math.max(4, lv * 66) + 8, y + 14, note, { mono: true, size: 9, color: g === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(sealBox(36, 262, 648, 26, '本章每 token 9 B 是最小载荷（组件间搬运下界）；4.4 §3.1 用 12 B（加元数据/其他 3 B）—— 差的 3 B 是元数据', 9.5));

  body.push(gradCard(UID, 'attn', 36, 300, 316, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="196" y="322" text-anchor="middle" font-size="11.5">瓶颈① driver 聚合内存</text>`);
  body.push(`<text class="dia-sub" x="196" y="340" text-anchor="middle" font-size="8">v0 sync 整批 DataProto 过 driver 一手，规模一大吃紧</text>`);
  body.push(gradCard(UID, 'attn', 368, 300, 316, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="526" y="322" text-anchor="middle" font-size="11.5">瓶颈② 往返延迟</text>`);
  body.push(`<text class="dia-sub" x="526" y="340" text-anchor="middle" font-size="8">single-controller 每阶段 dispatch/collect 一次 RPC 往返</text>`);

  body.push(cap(36, 376, '优化方向不是换更快链路，而是把聚合点从 driver 卸到分布式 CPU 存储（TransferQueue：tag→meta / value→storage，4.4）', { size: 9.5 }));
  body.push(cap(36, 394, '别和 inference 侧 KV cache 带宽瓶颈（PD 分离，inference 8.3）混：experience 是 CPU 侧数据，带宽低但体积随规模线性涨', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 410, body, { label: 'experience 带宽：512 prompt 乘组大小 8 乘 4096 token 得 1.678 乘 10 的 7 次方 token，乘每 token 9 字节得 151 MB，除 83.9 秒得 1.8 MB/s，比节点间 25 GB/s 低约 4 个数量级；瓶颈在 driver 聚合内存与 RPC 往返延迟，对策控制面数据面分离' }).svg();
}

/* ============================================================
 * 4.3 §2.1（block 0）— OpenRLHF NCCL 广播组：rank0 单发送方
 * ============================================================ */
function ncclBroadcastGroup() {
  const UID = 'c4g';
  const body = [];
  body.push(gradDefs(UID, [['attn', '#f8ebe6', '#f1d8cf'], ['plain', '#f4f0e3', '#ece4d0'], ['proj', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8']]));

  body.push(cap(36, 28, 'OpenRLHF 广播组：只有 rank0 当发送方 —— world = 1 + engines×TP = 13（v0.12.0）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'plain', 36, 48, 300, 150, '#c6c0af'));
  body.push(cap(52, 70, '训练侧（DeepSpeed ZeRO-3）', { size: 9.5, color: 'var(--ink-faint)' }));
  const tr = [[52, 80, 'attn', '#cf9d92', 'rank0', '唯一发送方'], [148, 80, 'plain', '#c6c0af', 'rank1', '只参与 gather'], [244, 76, 'plain', '#c6c0af', 'rank2…', '只参与 gather']];
  tr.forEach(([x, w, g, st, t, s]) => {
    body.push(gradCard(UID, g, x, 84, w, 48, st, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="104" text-anchor="middle" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="122" text-anchor="middle" font-size="7">${s}</text>`);
  });
  body.push(edge([148, 108], [132, 108], { pulse: true, dur: 0.9, delay: 0, uid: UID, eid: 'g1' }));
  body.push(arrowHead(132, 108, -1, 0));
  body.push(edge([244, 108], [228, 108], { pulse: true, dur: 0.9, delay: 0.2, uid: UID, eid: 'g2' }));
  body.push(arrowHead(228, 108, -1, 0));
  body.push(cap(52, 156, '① ZeRO-3 gather：把分片聚回 rank0 成全量', { size: 8.5 }));
  body.push(cap(52, 172, '其余训练 rank 只参与 gather，不当发送方', { size: 8.5 }));

  body.push(gradCard(UID, 'proj', 368, 48, 316, 150, '#aebcd2'));
  body.push(cap(384, 70, '推理侧（vLLM 引擎组 · 3 engines × TP=4）', { size: 9.5, color: 'var(--ink-faint)' }));
  [0, 1, 2].forEach((k) => {
    const x = 384 + k * 102;
    body.push(gradCard(UID, 'proj', x, 84, 92, 48, '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 46}" y="104" text-anchor="middle" font-size="10">engine${k}</text>`);
    body.push(`<text class="dia-sub" x="${x + 46}" y="122" text-anchor="middle" font-size="7">TP=4 · 4 worker</text>`);
  });
  body.push(cap(384, 156, '② 每个 vLLM worker 都收全量权重', { size: 8.5 }));
  body.push(cap(384, 172, 'world = 1 + 3×4 = 13 ranks', { mono: true, size: 8.5 }));

  // bus 两侧竖段都走卡外（左 x=20 < 卡左缘 36；右 x=700 > 卡右缘 684），不再穿卡内边距
  const bus = 'M 92 132 V 140 H 20 V 212 H 700 V 140 H 430';
  body.push(`<path class="dia-edge strong" d="${bus}"/>`);
  body.push(pathPulse(bus, { dur: 2.2, delay: 0.5 }));
  [430, 532, 634].forEach((x) => {
    body.push(`<path class="dia-edge strong" d="M ${x} 140 V 132"/>`);
    body.push(arrowHead(x, 132, 0, -1));
  });
  body.push(pathPulse('M 634 140 V 132', { dur: 0.6, delay: 2.0 }));
  body.push(cap(250, 206, '② NCCL broadcast(src=0) · 512 MiB chunk', { mono: true, size: 8.5, anchor: 'middle' }));

  body.push(cap(36, 240, '路径开关（L158）：colocate_all 且非 async → CUDA IPC（同卡零拷贝）；否则走 NCCL 跨节点广播', { size: 9 }));

  body.push(gradCard(UID, 'warm', 36, 258, 316, 52, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="196" y="280" text-anchor="middle" font-size="11">t_sync ≥ 2N_a/BW = rank0 出口下界</text>`);
  body.push(`<text class="dia-sub" x="196" y="298" text-anchor="middle" font-size="8">70B bf16 140 GB @25 GB/s → 5.6 s（training 8.5 式 2）</text>`);
  body.push(gradCard(UID, 'attn', 368, 258, 316, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="526" y="280" text-anchor="middle" font-size="11">训练侧扩卡不加速（单点出口）</text>`);
  body.push(`<text class="dia-sub" x="526" y="298" text-anchor="middle" font-size="8">16→32 卡：nixl 21.1→19.8 / nccl 21.7→21.5 s（持平，RFC）</text>`);
  body.push(edge([352, 284], [368, 284], { pulse: true, dur: 1.3, delay: 1.8, uid: UID, eid: 'b' }));
  body.push(arrowHead(368, 284, 1, 0));

  body.push(cap(36, 338, '破局① delta_sharded 稀疏化：只传变化的 1–3% 字节（>99% BF16 权重逐步不变；RL 每步只动一小撮，预训练每步全量）', { size: 9 }));
  body.push(cap(36, 356, '235B 实测 11.4–14.9 s vs nccl 246–266 s，~21×（H100，8+2 节点，offload on —— 基线含 offload 全量物化成本）', { size: 9 }));
  body.push(cap(36, 374, '破局② sharded_nixl 多发送方：每 rank 直接 WRITE 自己 shard 进 rollout buffer，无 all-gather、无 NCCL 组', { size: 9 }));
  body.push(cap(36, 392, '235B 6.35 s vs nixl 21.1 / nccl 21.7 s（B300，400 Gb/s RoCE，GDR，16→16）—— 破掉单点出口这个因子', { size: 9 }));
  body.push(sealBox(36, 408, 648, 26, '坑：三套 235B 数字勿横比 —— fully_async 23.70 s（H20）/ delta 246–266 s（H100 offload on）/ sharded_nixl 21.7 s（B300）配置各不同', 9.5));
  body.push(cap(36, 452, '单发送方是 nccl/nixl 的共同结构；后端选择 = 弹性×拓扑×硬件（nccl Low 须重建组 / nixl High 动态 ring）；broadcast_to_vllm 锚 L431', { size: 9 }));

  return scene(720, 468, body, { label: 'OpenRLHF NCCL 广播组：训练侧 ZeRO-3 gather 把分片聚回 rank0，rank0 作为唯一发送方 broadcast 到三个 vLLM 引擎各四个 worker，world 等于 1 加 3 乘 4 等于 13；colocate 且非 async 改走 CUDA IPC；单发送方出口下界 70B 跨节点 5.6 秒，训练扩卡不加速，破局靠稀疏化 delta 与多发送方 sharded_nixl' }).svg();
}

/* ============================================================
 * 4.3 §3.2（afterHeading）— weight sync 失败四环：检测主导
 * ============================================================ */
function weightSyncFailureRings() {
  const UID = 'c4h';
  const body = [];
  body.push(gradDefs(UID, [['attn', '#f8ebe6', '#f1d8cf'], ['op', '#f4f0e3', '#ece4d0'], ['proj', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '一个 rollout worker 中途死了：恢复走检测→隔离→重建→重同步四环，检测环占大头（≈70%）', { size: 12, color: 'var(--ink-soft)' }));

  const rings = [
    ['检测', '≥30.1 s', '4.295 s × 7 重试窗口', 'attn', '#cf9d92'],
    ['隔离', '2 s', 'GCS 标死亡 / 释 bundle / LB 摘除', 'op', '#c6c0af'],
    ['重建', '5 s', 'rendezvous + ncclCommInitRank', 'proj', '#aebcd2'],
    ['重同步', '≥5.6 s', '70B@25 GB/s 全量广播', 'warm', '#cbb98d'],
  ];
  rings.forEach(([t, v, note, g, st], i) => {
    const x = 36 + i * 166;
    body.push(gradCard(UID, g, x, 48, 150, 56, st));
    body.push(`<text class="dia-title" x="${x + 75}" y="70" text-anchor="middle" font-size="12">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 75}" y="90" text-anchor="middle" font-size="10">${v}</text>`);
    body.push(cap(x + 75, 122, note, { size: 7.5, anchor: 'middle' }));
    if (i < 3) {
      body.push(edge([x + 150, 76], [x + 166, 76], { pulse: true, dur: 1.0, delay: i * 0.4, uid: UID, eid: `f${i}` }));
      body.push(arrowHead(x + 166, 76, 1, 0));
    }
  });

  body.push(cap(36, 152, 'R_sync ≥ 30.1 + 2 + 5 + 5.6 = 42.7 s（教学构造，检测环取传输下界）', { mono: true, size: 9.5, weight: '650' }));
  const seg = [[30.1, 'seal'], [2, 'op'], [5, 'proj'], [5.6, 'warm']];
  let sx = 36;
  seg.forEach(([w, g], i) => {
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${sx}" y="160" width="${w * 12}" height="18" rx="3" fill="url(#${UID}-${g})"/>`);
    sx += w * 12 + 3;
  });
  body.push(cap(580, 172, '检测 ≈70%', { size: 9, color: 'var(--seal-deep)', weight: '650' }));

  body.push(gradCard(UID, 'attn', 36, 204, 316, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="196" y="226" text-anchor="middle" font-size="11">命题 1：rank0 死 → 整同步组失效</text>`);
  body.push(`<text class="dia-sub" x="196" y="244" text-anchor="middle" font-size="8">单发送方把 rank0 做成跨组单点（训练组 + 广播组）</text>`);
  body.push(gradCard(UID, 'warm', 368, 204, 316, 52, '#cbb98d'));
  body.push(`<text class="dia-title" x="526" y="226" text-anchor="middle" font-size="10.5">多发送方：单 rank 死只影响其 shard</text>`);
  body.push(`<text class="dia-sub" x="526" y="244" text-anchor="middle" font-size="7.5">接收方按 ownership 知缺哪块（边界：某层全部 expert 在死 rank）</text>`);

  body.push(cap(36, 284, '这 30.1 s 里整组阻塞：trainer 推不了下一步、其余 rollout 收不到新权重；1 GB 正常传 20 ms，一次超时等 4.3 s 是 215 倍', { size: 9 }));
  body.push(sealBox(36, 300, 648, 26, '想更快发现不能靠调小 IB_TIMEOUT（过小误判拥塞丢包）—— 靠应用层心跳/版本探针在传输层报错前主动探测；nixl 省重建环但不省检测环', 9.5));
  body.push(cap(36, 344, '两个组是独立 communicator：广播组失败本身不拖垮训练组；但 rank0 是两组成员，进程死亡同时打击两组', { size: 9.5 }));

  return scene(720, 360, body, { label: 'weight sync 失败恢复四环：检测至少 30.1 秒是 4.295 秒乘 7 次重试窗口，隔离 2 秒，重建 5 秒，重同步至少 5.6 秒，总至少 42.7 秒检测占七成；命题 1 单发送方 rank0 死整组失效，多发送方单 rank 死只影响其 shard；nixl 省重建环不省检测环' }).svg();
}

/* ============================================================
 * 4.3 §4.1（block 1）— AReaL 完全异步四组件 + interruptible generation
 * ============================================================ */
function arealAsyncTopology() {
  const UID = 'c4i';
  const body = [];
  body.push(gradDefs(UID, [['data', '#e9edf2', '#d9e1ea'], ['op', '#f4f0e3', '#ece4d0'], ['attn', '#f8ebe6', '#f1d8cf'], ['cache', '#f7edde', '#f0e1c8'], ['proj', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'AReaL 完全异步四组件：rollout 与训练解耦成独立推进的服务 —— 靠 interruptible generation 换权重', { size: 12, color: 'var(--ink-soft)' }));

  const comp = [
    [36, 56, 120, 44, 'data', '#9fb0c6', 'prompt dataset', ''],
    [200, 56, 180, 44, 'op', '#c6c0af', 'Rollout Controller', '桥接三者 · 读 dataset'],
    [440, 56, 244, 44, 'attn', '#cf9d92', 'Interruptible Rollout Worker', '持续生成，不等训练'],
    [440, 148, 244, 44, 'cache', '#cbb98d', 'Replay Buffer', '攒够 batch · 数据只用一次'],
    [200, 148, 180, 44, 'proj', '#aebcd2', 'Trainer Workers', '持续采样攒批即更新'],
    [36, 148, 120, 44, 'ok', '#a9bfa9', 'distributed', 'storage（参数）'],
  ];
  comp.forEach(([x, y, w, h, g, st, t, s]) => {
    body.push(gradCard(UID, g, x, y, w, h, st, 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="${s ? y + 18 : y + 26}" text-anchor="middle" font-size="10">${t}</text>`);
    if (s) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + 34}" text-anchor="middle" font-size="7.5">${s}</text>`);
  });

  body.push(edge([156, 78], [200, 78], { pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'd' }));
  body.push(arrowHead(200, 78, 1, 0));
  body.push(edge([380, 78], [440, 78], { pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 'gen' }));
  body.push(arrowHead(440, 78, 1, 0));
  body.push(cap(410, 70, 'generate', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge([650, 100], [650, 148], { pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'traj' }));
  body.push(arrowHead(650, 148, 0, 1));
  body.push(cap(660, 128, '轨迹+reward', { size: 8 }));
  body.push(edge([440, 170], [380, 170], { pulse: true, dur: 1.1, delay: 0.9, uid: UID, eid: 'batch' }));
  body.push(arrowHead(380, 170, -1, 0));
  body.push(cap(410, 162, '攒够 batch', { size: 8, anchor: 'middle' }));
  body.push(edge([200, 170], [156, 170], { pulse: true, dur: 1.0, delay: 1.2, uid: UID, eid: 'upd' }));
  body.push(arrowHead(156, 170, -1, 0));
  body.push(cap(178, 162, '更新', { size: 8, anchor: 'middle' }));
  const uw = 'M 330 100 V 122 H 620 V 100';
  body.push(`<path class="dia-edge dash" d="${uw}"/>`);
  body.push(pathPulse(uw, { dur: 1.6, delay: 1.5 }));
  body.push(arrowHead(620, 100, 0, -1));
  body.push(cap(475, 116, 'update_weights（每次模型更新后 · 中断全部在途）', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'ok', 36, 212, 648, 96, '#a9bfa9'));
  body.push(cap(52, 234, 'interruptible generation：中断粒度 = 全部在途，不是挑几条', { size: 9.5, color: 'var(--ink-faint)' }));
  const ist = [[52, '丢旧权重 KV', '旧权重算的 KV 丢弃'], [268, '新权重重算前缀', '≈284 ms（prefill）'], [484, '继续解码', '未完成序列至下次中断']];
  ist.forEach(([x, t, s], i) => {
    body.push(gradCard(UID, 'ok', x, 240, 180, 44, '#a9bfa9', 8));
    body.push(`<text class="dia-title" x="${x + 90}" y="258" text-anchor="middle" font-size="10.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + 90}" y="274" text-anchor="middle" font-size="7.5">${s}</text>`);
    if (i < 2) {
      body.push(edge([x + 180, 262], [x + 216, 262], { pulse: true, dur: 1.0, delay: 1.8 + i * 0.3, uid: UID, eid: `i${i}` }));
      body.push(arrowHead(x + 216, 262, 1, 0));
    }
  });
  body.push(cap(52, 298, '轨迹 = 跨版本 segment 拼接；前缀重建 ≈284 ms vs 重采 ≈41 s（~144×）；续跑请求重新入引擎，LB 按新版本分发', { size: 8.5 }));

  body.push(cap(36, 336, '论文部署：SGLang v0.4.6 + Megatron-Core v0.11.0 · SLURM · H800 64 节点×8 GPU · 节点间 RoCE 3.2 Tbps', { size: 9 }));
  body.push(cap(36, 354, '推理:训练 = 75:25（官方启发式，非从 80% profile 精确推出）；η=4 code / η=8 math · 32B 用 48 节点 · 端到端 2.77× vs 同步', { size: 9 }));
  body.push(sealBox(36, 370, 648, 26, 'repo 与论文版本差：调度器 local/ray/slurm（Ray 是 repo 现状，论文 SLURM）；staleness 现名 max_head_offpolicyness', 9.5));
  body.push(cap(36, 414, 'weight update 三模式 disk/xccl/AWEX；AReaL 2.0 拆四服务，PairRegistry 管跨服务版本配对；agent_service Gateway→Router→DataProxy→Worker', { size: 9 }));

  return scene(720, 430, body, { label: 'AReaL 完全异步四组件：Rollout Controller 读 dataset 调 generate 到 Interruptible Rollout Worker，轨迹加 reward 入 Replay Buffer，Trainer Workers 攒够 batch 更新参数存 distributed storage 数据只用一次，模型更新后 controller 调 update_weights 中断在途生成，丢旧 KV 新权重重算前缀继续解码，轨迹跨版本拼接；部署 75 比 25 端到端 2.77 倍' }).svg();
}

/* ============================================================
 * 4.3 §5.2（afterHeading）— AReaL 准入式：cap 住 Q 与 staleness
 * ============================================================ */
function arealAdmissionCap() {
  const UID = 'c4p';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'AReaL 准入式：提交新生成请求前先查 batch 序号有没有超前太多，超了就拒 —— 直接把在途量 Q 和 staleness 帽住', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 48, 316, 64, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="196" y="72" text-anchor="middle" font-size="12">⌊(N_r − 1)/B⌋ ≤ i + η（式 3）</text>`);
  body.push(`<text class="dia-sub" x="196" y="92" text-anchor="middle" font-size="8">第 N_r 条轨迹的 batch 序号 ≤ 当前版本 i + 预算 η</text>`);
  body.push(gradCard(UID, 'cool', 368, 48, 316, 64, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="526" y="72" text-anchor="middle" font-size="12">Q ≤ η + 1（式 4）</text>`);
  body.push(`<text class="dia-sub" x="526" y="92" text-anchor="middle" font-size="8">在途 batch 数被帽住 → staleness Δ̄ = Q/b ≤ η</text>`);
  body.push(edge([352, 80], [368, 80], { pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'a' }));
  body.push(arrowHead(368, 80, 1, 0));

  body.push(cap(36, 140, '代入教学算例（B=64、i=10、η=4）：', { size: 10 }));
  const rows = [
    ['N_r 上界', 960, '64 × (10+4+1) = 960 条轨迹', false],
    ['已消费', 640, 'i·B = 10×64 = 640 条', false],
    ['在途 Q', 5, '≤ η+1 = 5 batch = 320 条轨迹', true],
  ];
  rows.forEach(([lab, v, note, hot], i) => {
    const y = 154 + i * 34;
    body.push(cap(150, y + 14, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="160" y="${y}" width="${v * 0.42}" height="18" rx="4" fill="${hot ? 'url(#' + UID + '-seal)' : 'url(#' + UID + '-warm)'}"/>`);
    body.push(cap(160 + v * 0.42 + 8, y + 14, note, { mono: true, size: 9, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 268, '反读式 (2)：Δ̄ = Q/b ≤ 5/1.25 = 4 版本 = η —— 准入式把每条轨迹的 staleness 直接帽在预算内', { size: 9.5, weight: '650' }));

  body.push(cap(36, 296, 'controller 跟踪 N_r 与 i，拒绝违反约束的新生成请求，并优先取老轨迹组批；η=0 退化为同步', { size: 9.5 }));
  body.push(sealBox(36, 312, 648, 26, '代价：rollout 被拒请求后空闲（§5.3 守恒里「空闲」那一支）；320 条轨迹占多少内存的字节计算归 4.4 §3', 9.5));

  return scene(720, 350, body, { label: 'AReaL 准入式：batch 序号不超过当前版本加 eta（式3），推出在途 Q 不超过 eta 加 1（式4）；B64 i10 eta4 得 N_r 上界 960 已消费 640 在途 Q 不超过 5 batch 即 320 轨迹，反读 staleness 不超过 4 等于 eta；代价是 rollout 被拒后空闲' }).svg();
}

/* ============================================================
 * 4.3 §5.3（afterHeading）— staleness 四机制对照 + 守恒
 * ============================================================ */
function stalenessFourMechanisms() {
  const UID = 'c4j';
  const body = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#e9edf2', '#d9e1ea'], ['data', '#f4f0e3', '#ece4d0'], ['cache', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '同一份 staleness 预算，四个框架在四个不同执行点强制 —— 守恒 G = min(1,c/b) 与机制无关，机制只改损失形态', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'cool', 36, 44, 648, 52, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="360" y="66" text-anchor="middle" font-size="12">Q = Δ̄·b（命题 2，版本为时钟的 Little 定律）</text>`);
  body.push(`<text class="dia-sub" x="360" y="84" text-anchor="middle" font-size="8">Δ̄ = 平均 staleness · b = 生产速率 batch/版本 · Q = 在途+排队 batch 数；压 Δ̄ 要么压 Q（准入/驱逐）要么压 b（限速）</text>`);

  const cards = [
    ['AReaL 准入', 'controller 拒生成请求', '式 (3) cap Q ≤ η+1', '损失：rollout 空闲（被拒）', '轨迹跨版本 segment', 'attn', '#cf9d92'],
    ['verl V1 驱逐-回填', 'replay buffer', 'threshold 8 · drop/wait', 'evict k → refill k', '损失：被驱逐算力浪费', 'proj', '#9fb0c6'],
    ['fully_async 限速', '生产速率', 'staleness_threshold 0.1', 'MessageQueue 满则丢', '损失：满丢样本', 'data', '#c6c0af'],
    ['OpenRLHF 队列深度', 'bounded queue', 'async_queue_size 默认 1', '满则阻塞生产者', 'VLLMLock 保批内一致', 'cache', '#cbb98d'],
  ];
  cards.forEach(([title, l1, l2, l3, l4, g, st], i) => {
    const x = 36 + i * 162;
    body.push(gradCard(UID, g, x, 116, 150, 128, st));
    body.push(cap(x + 12, 138, title, { size: 10.5, weight: '650', color: 'var(--ink)' }));
    body.push(cap(x + 12, 160, l1, { size: 8 }));
    body.push(cap(x + 12, 176, l2, { size: 8 }));
    body.push(cap(x + 12, 192, l3, { size: 8 }));
    body.push(cap(x + 12, 208, l4, { size: 8, color: 'var(--seal-deep)' }));
    body.push(cap(x + 12, 230, ['论文 v5 / repo 现名', 'v0.9.1 V1 async', 'v0.9.1（HEAD 迁 recipe）', 'v0.12.0'][i], { size: 7 }));
  });

  body.push(gradCard(UID, 'attn', 36, 264, 316, 52, '#cf9d92'));
  body.push(`<text class="dia-title dia-mono" x="196" y="286" text-anchor="middle" font-size="11">命题 3：G = c/b = 0.8（b=1.25, c=1）</text>`);
  body.push(`<text class="dia-sub" x="196" y="304" text-anchor="middle" font-size="8">准入空闲 20% = 驱逐浪费 20% —— 超额生产必须被空闲或浪费掉</text>`);
  body.push(gradCard(UID, 'cool', 368, 264, 316, 52, '#aebcd2'));
  body.push(`<text class="dia-title" x="526" y="286" text-anchor="middle" font-size="11">要提 G 得提 c（训练更快）或降 b</text>`);
  body.push(`<text class="dia-sub" x="526" y="304" text-anchor="middle" font-size="8">换机制不改 G；选型据损失形态与一致性，不据「哪个吞吐高」</text>`);
  body.push(edge([352, 290], [368, 290], { pulse: true, strong: true, dur: 1.3, delay: 0.8, uid: UID, eid: 'g' }));
  body.push(arrowHead(368, 290, 1, 0));

  body.push(cap(36, 344, 'AReaL 准入例（B=64, i=10, η=4）：N_r ≤ 960，已消费 640 → Q ≤ 5 batch = 320 轨迹；Δ̄ ≤ 4 = η（直接 cap）', { mono: true, size: 9 }));
  body.push(cap(36, 366, 'verl V1 三因并集：staleness drop / DAPO 组过滤 / rollout failure → evict k → refill k；wait 只阻塞；threshold=null 关版本控制', { size: 9 }));
  body.push(sealBox(36, 382, 648, 26, 'OpenRLHF async 默认仍保批内权重一致（VLLMLock：生成与换权重不在同一引擎重叠）；--train.partial_rollout_enable 才打破', 9.5));
  body.push(cap(36, 426, 'fully_async MessageQueue = CPU-only actor（num_cpus=2）满则丢；step switching 把空闲窗借给生成，回收 G 的空闲损失（4.2）', { size: 9 }));

  return scene(720, 442, body, { label: 'staleness 四机制对照：Q 等于平均 staleness 乘生产速率 b；AReaL 准入在 controller 拒生成 cap Q 小于等于 eta 加 1，verl V1 在 buffer 驱逐回填 threshold 8，fully_async 限速生产满则丢，OpenRLHF 队列深度 1 阻塞生产者 VLLMLock 保批内一致；命题 3 守恒 G 等于 c 除 b 等于 0.8 机制无关' }).svg();
}

/* ============================================================
 * 4.3 §6（afterHeading）— 抢占与恢复的编排顺序
 * ============================================================ */
function preemptionOrder() {
  const UID = 'c4q';
  const body = [];
  body.push(gradDefs(UID, [['seal', '#c4503f', '#a83228'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '抢占一个 rollout replica 的顺序不可换：先切路由 → 再杀在途请求 → 最后释显存（verl dynamic_schedule）', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    [36, 200, 'remove_replicas', '先切路由', '防 retry 回路由到将死 replica', 'seal', '#a83228'],
    [260, 200, 'abort_replicas', '再杀在途请求', 'in-flight 由 LB 重分给 standalone 续跑', 'warm', '#cbb98d'],
    [484, 200, 'sleep_replicas', '最后释显存', '释 KV + offload 权重', 'cool', '#aebcd2'],
  ];
  steps.forEach(([x, w, t, s, note, g, st], i) => {
    body.push(gradCard(UID, g, x, 48, w, 76, st));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="72" text-anchor="middle" font-size="11"${i === 0 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="90" text-anchor="middle" font-size="9"${i === 0 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${s}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="108" text-anchor="middle" font-size="7.5"${i === 0 ? ' style="fill:var(--paper-raised)" fill="var(--paper-raised)"' : ''}>${note}</text>`);
    if (i < 2) {
      body.push(edge([x + w, 86], [x + 224, 86], { pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(x + 224, 86, 1, 0));
    }
  });
  body.push(cap(36, 148, '顺序换了就错：先释显存会让在途请求读到空 KV；先杀请求不切路由会让 retry 又路由回来。activate 反向：add → resume_generation', { size: 9.5 }));

  body.push(cap(36, 176, '两层正确性边界对照：引擎管「KV 何时失效」（inference 5.4 §6 命题 4），编排管「请求何时改道」—— 各司其职', { size: 9.5 }));

  // 重建 vs 重采 成本条
  // 两条 bar 同一线性尺度 7 px/s：0.284 s → 2.0px、41 s → 287px，条长比 144× 与标签一致
  body.push(cap(36, 208, '抢占后恢复的两条路（inference 9.3 §5；条长同一线性尺度，1 s = 7 px）：', { size: 10 }));
  body.push(cap(150, 229, '前缀重建', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="218" width="${(0.284 * 7).toFixed(1)}" height="16" rx="1" fill="url(#${UID}-ok)"/>`);
  body.push(cap(160 + 0.284 * 7 + 8, 230, '≈284 ms（一次 prefill，条长只有约 2 px）', { mono: true, size: 9 }));
  body.push(cap(150, 253, '丢弃重采', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="242" width="${41 * 7}" height="16" rx="4" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 41 * 7 + 8, 254, '≈41 s（287 px）—— 重建便宜约 144×', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 288, 'step switching（V1 separate_async）把 trainer 步末等样本的空闲窗借给 rollout 帮生成（switch_threshold_ratio=0.4）；不能与 rollout PD 分离同用', { size: 9 }));
  body.push(sealBox(36, 304, 648, 26, '权衡：interruptible 每次版本更新都中断在途、付前缀重建；不中断则长轨迹独占资源拖住迭代 —— 用可控重建成本换尾部阻塞消除', 9.5));

  return scene(720, 342, body, { label: '抢占顺序 remove_replicas 先切路由、abort_replicas 再杀在途请求由 LB 重分续跑、sleep_replicas 最后释 KV 与 offload 权重，顺序不可换，activate 反向；前缀重建 284 ms 对丢弃重采 41 s 便宜约 144 倍；step switching 借空闲窗' }).svg();
}

/* ============================================================
 * 4.4 §1（block 0）— RL 数据管线全景：TransferQueue tag→meta / value→storage
 * ============================================================ */
function rlDataPipelinePanorama() {
  const UID = 'c4k';
  const body = [];
  body.push(gradDefs(UID, [['data', '#e9edf2', '#d9e1ea'], ['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#eef1f4', '#e2e7ec'], ['op', '#f4f0e3', '#ece4d0'], ['cache', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '一条轨迹从 prompt 到梯度：TransferQueue 把元数据（tag）与载荷（value）拆到两类组件 —— 控制面/数据面分离', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'data', 36, 48, 140, 44, '#9fb0c6', 8));
  body.push(`<text class="dia-title" x="106" y="66" text-anchor="middle" font-size="10.5">prompt dataset</text>`);
  body.push(`<text class="dia-sub" x="106" y="82" text-anchor="middle" font-size="8">采样</text>`);
  body.push(gradCard(UID, 'attn', 36, 140, 140, 56, '#cf9d92', 8));
  body.push(`<text class="dia-title" x="106" y="162" text-anchor="middle" font-size="11">rollout 引擎池</text>`);
  body.push(`<text class="dia-sub" x="106" y="180" text-anchor="middle" font-size="7.5">Θ = 2×10⁵ tokens/s</text>`);
  body.push(gradCard(UID, 'proj', 36, 252, 140, 56, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="106" y="274" text-anchor="middle" font-size="11">reward 服务</text>`);
  body.push(`<text class="dia-sub" x="106" y="292" text-anchor="middle" font-size="7">RM GPU/规则 CPU/沙箱 CPU</text>`);

  body.push(gradCard(UID, 'cache', 280, 120, 220, 190, '#cbb98d'));
  body.push(cap(296, 142, 'replay buffer · TransferQueue', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'op', 296, 152, 188, 48, '#c6c0af', 8));
  body.push(`<text class="dia-title dia-mono" x="390" y="172" text-anchor="middle" font-size="10">tag → meta server</text>`);
  body.push(`<text class="dia-sub" x="390" y="188" text-anchor="middle" font-size="7.5">controller · 字段就绪才可消费</text>`);
  body.push(gradCard(UID, 'cache', 296, 228, 188, 56, '#cbb98d', 8));
  body.push(`<text class="dia-title dia-mono" x="390" y="250" text-anchor="middle" font-size="9.5">value → storage units</text>`);
  body.push(`<text class="dia-sub" x="390" y="268" text-anchor="middle" font-size="7">分布式 CPU DRAM · 可选 SSD offload</text>`);

  body.push(gradCard(UID, 'ok', 560, 140, 124, 56, '#a9bfa9', 8));
  body.push(`<text class="dia-title" x="622" y="162" text-anchor="middle" font-size="10.5">trainer 训练池</text>`);
  body.push(`<text class="dia-sub" x="622" y="180" text-anchor="middle" font-size="8">采就绪 batch</text>`);

  body.push(edge([106, 92], [106, 140], { pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 's' }));
  body.push(arrowHead(106, 140, 0, 1));
  // tag/value 分离：rollout 的就绪元数据走 tag→meta server（虚线控制面），
  // 轨迹载荷（tokens+logprobs+mask）走 value→storage units（实线数据面）；reward 的 score 也并入 value
  body.push(edge([176, 152], [296, 164], { dash: true, pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'meta' }));
  body.push(arrowHead(296, 164, 1, 0));
  body.push(cap(236, 146, '就绪元数据（tag）', { size: 8, anchor: 'middle' }));
  body.push(edge([176, 184], [296, 238], { pulse: true, strong: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'traj' }));
  body.push(arrowHead(296, 238, 1, 0));
  body.push(cap(236, 230, '轨迹载荷', { size: 8.5, anchor: 'middle' }));
  body.push(cap(236, 242, 'tokens+logprobs+mask', { mono: true, size: 7, anchor: 'middle' }));
  body.push(edge([106, 196], [106, 252], { pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'resp' }));
  body.push(arrowHead(106, 252, 0, 1));
  body.push(cap(116, 228, 'response', { mono: true, size: 8 }));
  body.push(edge([176, 280], [296, 256], { pulse: true, dur: 1.2, delay: 0.9, uid: UID, eid: 'sc' }));
  body.push(arrowHead(296, 256, 1, 0));
  body.push(cap(236, 258, 'score', { mono: true, size: 8, anchor: 'middle' }));
  body.push(edge([484, 256], [560, 168], { pulse: true, strong: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'batch' }));
  body.push(arrowHead(560, 168, 1, 0));
  const nw = 'M 622 196 V 340 H 20 V 168 H 36';
  body.push(`<path class="dia-edge strong" d="${nw}"/>`);
  body.push(pathPulse(nw, { dur: 2.0, delay: 1.5 }));
  body.push(arrowHead(36, 168, 1, 0));
  body.push(cap(360, 334, '新权重 → rollout（4.3 weight sync）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 322, '流式：每条 rollout 完立即算 reward（standalone RM / rule / sandbox）', { size: 7.5 }));

  body.push(cap(36, 372, 'key 三段：{uid}_{session_id}_{index} —— uid=prompt 采样生成 · session_id=GRPO 组 [0,n_grp) · index=组内轨迹序；raw prompt 另存 key uid', { size: 8.5 }));
  body.push(cap(36, 390, 'status 跟踪组采样 pending/running/finished/failure；字段就绪才可消费 = 流式解耦键：rollout 写完 tokens 即下一条', { size: 9 }));
  body.push(sealBox(36, 406, 648, 26, 'verl 128×H100 多模态 +49.1%；Dressage 32 节点 master 数据面峰值内存 −91%（是分布形态变了，不是总容量降）—— 多模态设定，勿外推文本', 9.5));
  body.push(cap(36, 450, '每任务独立消费历史，同字段多任务互不干扰；SimpleStorage 按行数均衡（不计 payload，官方自认局限）；载荷从 GPU 显存逐步外移到分布式 CPU', { size: 9 }));

  return scene(720, 466, body, { label: 'RL 数据管线全景：prompt dataset 采样进 rollout 引擎池，rollout 把就绪元数据写 tag 到 meta server、把轨迹载荷 tokens logprobs mask 写 value 到分布式 CPU storage units，response 送 reward 打分、score 也写入 value，trainer 采全字段就绪 batch 训练，新权重经 weight sync 回 rollout；字段就绪才可消费解耦各级，key 三段 uid session index' }).svg();
}

/* ============================================================
 * 4.4 §4.2（afterHeading）— RM sizing：prefill-only → 11 卡
 * ============================================================ */
function rmSizing() {
  const UID = 'c4r';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'RM 打分只算一遍前向、不逐 token 生成（prefill-only）—— 容量走算力闸，套 inference 9.1 式 (6) 换 RL 负载', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'ok', 36, 48, 648, 44, '#a9bfa9'));
  body.push(`<text class="dia-title" x="360" y="66" text-anchor="middle" font-size="11">命题 1：scoring 输入整条轨迹已给定，前向一遍出分，无自回归串行 → decode 带宽闸不适用</text>`);
  body.push(`<text class="dia-sub" x="360" y="82" text-anchor="middle" font-size="8">只剩 prefill 算力闸：n_RM ≥ λ_rm·f_rm / (F_P·ρ)</text>`);

  // f_rm 两项
  body.push(cap(36, 120, '每条轨迹 scoring FLOPs（式 3，T = 1024+4096 = 5120）：', { size: 10 }));
  body.push(cap(150, 141, '线性项', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="130" width="${7.168 * 40}" height="16" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(cap(160 + 7.168 * 40 + 8, 142, '7.168×10¹³（2N_rm·T）', { mono: true, size: 9 }));
  body.push(cap(150, 165, 'attention', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="154" width="${0.6872 * 40}" height="16" rx="4" fill="url(#${UID}-cool)"/>`);
  body.push(cap(160 + 0.6872 * 40 + 8, 166, '6.872×10¹²（占 8.7%）', { mono: true, size: 9 }));
  body.push(cap(36, 190, '合 f_rm = 7.855×10¹³ FLOPs/轨迹', { mono: true, size: 9.5, weight: '650' }));

  // 负载 → 卡数
  body.push(cap(36, 218, 'RL 负载：轨迹完成率 λ_rm = Θ/T̄_out = 2×10⁵/4096 = 48.83 req/s（Θ 已含组大小 8，不再乘）', { size: 9.5 }));
  body.push(gradCard(UID, 'seal', 36, 232, 316, 52, '#a83228'));
  body.push(`<text class="dia-title dia-mono" x="196" y="254" text-anchor="middle" font-size="11" style="fill:var(--paper-raised)" fill="var(--paper-raised)">n_RM ≥ 3.836×10¹⁵ / (4.9475×10¹⁴×0.72)</text>`);
  body.push(`<text class="dia-sub dia-mono" x="196" y="272" text-anchor="middle" font-size="9" style="fill:var(--paper-raised)" fill="var(--paper-raised)">= 10.77 → 向上取整 11 张 GPU（式 4）</text>`);
  body.push(gradCard(UID, 'ok', 368, 232, 316, 52, '#a9bfa9'));
  body.push(`<text class="dia-title" x="526" y="254" text-anchor="middle" font-size="11">RLVR 规则路径：这 11 卡整个省掉</text>`);
  body.push(`<text class="dia-sub" x="526" y="272" text-anchor="middle" font-size="8">reward 换 CPU 验证器，代价是 CPU 核与验证时间</text>`);

  body.push(cap(36, 312, '长轨迹 scoring 是 RL reward 的算力大头：48.83 req/s 但 T=5120 长输入、无命中折减，FLOPs 需求比短输入混合负载更高', { size: 9.5 }));
  body.push(sealBox(36, 328, 648, 26, '坑：Θ 是总 token 率、已折进 GRPO 组大小 —— sizing 再乘 n_grp 就双重计数；colocate 批量到达 vs standalone 流式到达改变 reward 延迟形态', 9.5));

  return scene(720, 366, body, { label: 'RM sizing：scoring 是 prefill-only 无 decode 走算力闸；f_rm 线性项 7.168e13 加 attention 6.872e12 合 7.855e13 FLOPs；lambda_rm 48.83 req/s 不乘组大小；n_RM 大于等于 10.77 取整 11 卡；RLVR 规则路径省掉全部 11 卡' }).svg();
}

/* ============================================================
 * 4.4 §5.2（afterHeading）— 沙箱并发 / 启动：Little 定律
 * ============================================================ */
function sandboxConcurrency() {
  const UID = 'c4s';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '代码沙箱开多少并发：Little 定律 C = 到达率 × 执行时间；吞吐上界 = 并发闸 / 执行时间，与到达率无关', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'warm', 36, 48, 316, 64, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="196" y="72" text-anchor="middle" font-size="12">C = λ_code · t_exec（式 5）</text>`);
  body.push(`<text class="dia-sub" x="196" y="92" text-anchor="middle" font-size="8">12.21 req/s × 0.5 s = 6.1 个并发沙箱</text>`);
  body.push(gradCard(UID, 'cool', 368, 48, 316, 64, '#aebcd2'));
  body.push(`<text class="dia-title dia-mono" x="526" y="72" text-anchor="middle" font-size="12">吞吐上界 = 闸 / t_exec</text>`);
  body.push(`<text class="dia-sub" x="526" y="92" text-anchor="middle" font-size="8">256 / 0.5 = 512 req/s（闸满时）</text>`);

  // 并发 vs 闸
  body.push(cap(36, 140, '稳态并发 6.1 远低于 max_concurrent 256 闸（条长按比例）：', { size: 10 }));
  body.push(cap(150, 161, '并发 C', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="150" width="${6.1 * 1.8}" height="16" rx="4" fill="url(#${UID}-warm)"/>`);
  body.push(cap(160 + 6.1 * 1.8 + 8, 162, '6.1', { mono: true, size: 9 }));
  body.push(cap(150, 185, '并发闸', { size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="174" width="${256 * 1.8}" height="16" rx="4" fill="url(#${UID}-cool)"/>`);
  body.push(cap(160 + 256 * 1.8 + 8, 186, '256', { mono: true, size: 9 }));

  body.push(cap(36, 214, '难题 t_exec=2 s：C = 24.4、上界降到 128 req/s —— 执行时间一变，闸就可能成瓶颈（λ_code > 128 时）', { size: 9.5 }));

  // 启动占比
  body.push(cap(36, 244, '启动开销占比（lite < 100 ms）：', { size: 10 }));
  body.push(`<rect class="dia-zone dia-zone-ink" x="36" y="254" width="300" height="16" rx="4"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="38" y="256" width="${0.167 * 296}" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(36 + 0.167 * 296 + 8, 266, '启动 0.1 s 占 16.7%（0.1/(0.5+0.1)）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 292, 'warm pool 预启动把这 16.7% 摊掉（容量/命中率归 9.2）；verl reward 阶段降 10–30% = 沙箱执行移出 rollout 关键路径、独立 CPU 池流式并行', { size: 9.5 }));
  body.push(sealBox(36, 308, 648, 26, '坑：lite <100 ms 是容器内原语组合创建开销，不是 microVM boot —— 别和 FC 125 ms / gVisor Sentry 内存跨沙箱误比（选型归 9.1）', 9.5));

  return scene(720, 346, body, { label: '沙箱并发：Little 定律 C 等于到达率 12.21 乘执行 0.5 秒得 6.1 远低于 256 闸；吞吐上界等于闸除执行时间 512 req/s，难题 2 秒时 C24.4 上界 128；启动 0.1 秒占 16.7% 由 warm pool 摊掉；lite 非 microVM boot' }).svg();
}

/* ============================================================
 * 4.4 §6（afterHeading）— 数据管线背压吞吐：三级速率匹配
 * ============================================================ */
function pipelineBackpressure() {
  const UID = 'c4l';
  const body = [];
  body.push(gradDefs(UID, [['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['cache', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '管线满了谁先停：稳态三级速率相等，有效吞吐取最小；扰动让 buffer 涨、背压向上游传', { size: 12, color: 'var(--ink-soft)' }));

  const st = [
    ['rollout r_roll', 'Θ/T̄_out = 48.83 traj/s', 'attn', '#cf9d92'],
    ['reward r_rew', '11×F_Pρ/f_rm = 49.9 traj/s', 'proj', '#aebcd2'],
    ['trainer r_train', 'B/τ_t = 512/10.486 = 48.83', 'ok', '#a9bfa9'],
  ];
  st.forEach(([t, s, g, stt], i) => {
    const x = 36 + i * 224;
    body.push(gradCard(UID, g, x, 48, 200, 56, stt));
    body.push(`<text class="dia-title dia-mono" x="${x + 100}" y="70" text-anchor="middle" font-size="11">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 100}" y="88" text-anchor="middle" font-size="8.5">${s}</text>`);
    if (i < 2) {
      body.push(edge([x + 200, 76], [x + 224, 76], { pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(x + 224, 76, 1, 0));
    }
  });
  body.push(cap(36, 128, 'τ_t = B/r_roll = 10.486 s（教学构造，未舍入中间值复算 —— 用舍入 10.49 会得 48.81）；reward 的 11 卡恰够（§4 sizing）', { size: 9, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'attn', 36, 148, 648, 52, '#cf9d92'));
  body.push(`<text class="dia-title" x="360" y="170" text-anchor="middle" font-size="11">有效吞吐 = min(r_roll, r_rew, r_train) —— 三级匹配，瓶颈不在稳态速率而在扰动</text>`);
  body.push(`<text class="dia-sub" x="360" y="188" text-anchor="middle" font-size="8">rollout surge（长尾完成集中）→ r_roll 瞬时超 r_train → buffer 涨 → 背压传回 rollout（4.3 准入/限速/队列深度）</text>`);

  body.push(cap(36, 228, '背压传播：buffer 满 → 在途 Q 涨 → staleness Δ̄ = Q/b 涨（4.3 式 2）→ 触发准入拒绝/驱逐/限速 —— 容量定 Q 上界，Q 上界定 staleness 上界', { size: 9 }));

  body.push(gradCard(UID, 'cache', 36, 248, 316, 52, '#cbb98d'));
  body.push(`<text class="dia-title dia-mono" x="196" y="270" text-anchor="middle" font-size="11">Mem_buf = Q·B·T·b_tok ≈ 1.0 GB</text>`);
  body.push(`<text class="dia-sub" x="196" y="288" text-anchor="middle" font-size="8">η=4 → Q=5 · B=512 · T=32768 · b_tok=12 B（式 2）</text>`);
  body.push(gradCard(UID, 'ok', 368, 248, 316, 52, '#a9bfa9'));
  body.push(`<text class="dia-title" x="526" y="270" text-anchor="middle" font-size="11.5">分布放，别集中</text>`);
  body.push(`<text class="dia-sub" x="526" y="288" text-anchor="middle" font-size="8">−91% 是峰值内存形态非总容量；长 CoT 漂移/多模态推紧</text>`);
  body.push(edge([352, 274], [368, 274], { pulse: true, dur: 1.3, delay: 0.9, uid: UID, eid: 'm' }));
  body.push(arrowHead(368, 274, 1, 0));

  body.push(cap(36, 328, 'R_exp = Θ·b_tok = 2×10⁵×12 = 2.4 MB/s（式 1）—— 链路 25 GB/s 利用率 0.0096%；weight sync 7B 每步 14 GB 是 experience 秒级流量的数千倍', { size: 9 }));
  body.push(sealBox(36, 344, 648, 26, 'b_tok = 12 B（ids 4 + logprobs 4 + mask 1 + 元数据 3）vs 4.2 的 9 B 最小载荷 —— 差的 3 B 是元数据；多模态须重算载荷（+49.1% 是多模态设定）', 9.5));
  body.push(cap(36, 388, 'RM sizing（命题 1 prefill-only）：f_rm = 7.855×10¹³ FLOPs；λ_rm = 48.83（Θ 已含 n_grp=8 不乘）；n_RM ≥ 10.77 → 11 卡；RLVR 省掉全部 11 卡', { size: 9 }));

  return scene(720, 404, body, { label: '管线背压吞吐：rollout 48.83 轨迹每秒 reward 11 卡 49.9 trainer 512 除 10.486 秒 48.83 三级匹配取最小；扰动 buffer 涨 Q 涨 staleness 涨触发背压；buffer 容量约 1.0 GB 分布放别集中；写速率 2.4 MB/s 链路利用率万分之零点九六' }).svg();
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
    title: 'STRICT_PACK 容量约束：b·g ≤ F_gpu = A_gpu − U_used（空闲数 + 占用反例）',
    svg: strictPackCapacity,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    afterHeading: /^## 6\. /,
    title: 'autoscaler 伸缩决策：需求折 Pod 再截断（D=16→2 / D=100→10 上限）',
    svg: autoscalerDecision,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    afterHeading: /^## 7\. /,
    title: 'GCS FT 恢复：R_gcs = 42 s ≪ worker 600 s（无 FT 整集群重建）',
    svg: gcsFtRecovery,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/01-kuberay-ray-cluster',
    afterHeading: /^## 8\. /,
    title: 'Kueue 两层 gang：配额准入整集群 + Ray PG 原子预留 bundle',
    svg: kueueTwoLayerGang,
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
    afterHeading: /^## 3\. /,
    title: 'verl 放置链：ResourcePool→PG→bundle→actor（CPU:3/GPU:1 语义）',
    svg: verlPlacementChain,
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
    title: 'experience 带宽：1.8 MB/s ≪ 链路（每 token 9B，瓶颈在聚合与延迟）',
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
    afterHeading: /^### 5\.2 /,
    title: 'AReaL 准入式：cap Q ≤ η+1、staleness ≤ η（B=64/i=10/η=4 → Q≤5）',
    svg: arealAdmissionCap,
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
    slug: '04-ray-rl-orchestration/03-weight-sync-async-rl-orchestration',
    afterHeading: /^## 6\. /,
    title: '抢占顺序：remove→abort→sleep（先切路由再杀请求再释显存）',
    svg: preemptionOrder,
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
    afterHeading: /^### 4\.2 /,
    title: 'RM sizing：prefill-only 算力闸 → n_RM = 11（RLVR 省掉全部 11 卡）',
    svg: rmSizing,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/04-rl-data-pipeline-reward-services',
    afterHeading: /^### 5\.2 /,
    title: '沙箱并发：C = λ·t = 6.1 ≪ 256 闸（上界 512 req/s · 启动 16.7%）',
    svg: sandboxConcurrency,
  },
  {
    dim: 'cluster',
    slug: '04-ray-rl-orchestration/04-rl-data-pipeline-reward-services',
    afterHeading: /^## 6\. /,
    title: '背压吞吐：三级匹配 48.83/49.9/48.83（τ_t=10.486 s，b_tok=12 B）',
    svg: pipelineBackpressure,
  },
];