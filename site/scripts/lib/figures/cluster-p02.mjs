// cluster P2（02-batch-scheduling）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡+软阴影+缓动脉冲+生长条+朱砂 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6。
// 图内文字讲人话：标签用日常描述，数字保留；机制与标签一致。
// census：2.1 block0 死锁见证 / block1 Volcano 会话循环；2.2 block0 cohort 两阶段；
//         2.3 block0 fabric/rail；2.4 block0 终态份额图。
// 签名插入：2.1 §3 原生 gang 链 / 2.2 §1 配额层级 + §2 三级份额 + §4 整组抢占搁浅 /
//           2.3 §3 拓扑对象 + §4 放置目标 + §5 放置环代价 + §6 调度接线 /
//           2.4 §2 主导份额定义 + §4 五性质反例 + §5 离散桥与单调性 + §6 平台三层。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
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

// 设计化 callout（朱砂淡染底 + 朱砂深字），取代密集 monospace dump
const sealCallout = (x, y, w, text, size = 10) =>
  `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + 17, text, { size, color: 'var(--seal-deep)' });
const sunkPanel = (x, y, w, text, size = 10.5) =>
  `<rect x="${x}" y="${y}" width="${w}" height="26" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + 17, text, { mono: true, size, weight: '650' });

/* ============================================================
 * 2.1 §2（block 0）— gang 死锁见证：2 张卡两作业各持 1 互等
 * ============================================================ */
function gangDeadlockWitness() {
  const UID = 'c2a';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'gang 死锁见证：池里 2 张卡，两个作业各要 2 张——各拿 1 张互相等，谁也让不出来', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 46, w: 300, h: 152, label: 'GPU 池：2 张卡全被占，空闲 0' }));
  body.push(gradCard(UID, 'bad', 52, 78, 128, 50, '#cf9d92', 8));
  body.push(cap(116, 98, 'GPU0 · 作业A', { size: 10.5, anchor: 'middle', weight: '650' }));
  body.push(cap(116, 116, 'rank0 在跑，等 rank1', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 196, 78, 128, 50, '#cf9d92', 8));
  body.push(cap(260, 98, 'GPU1 · 作业B', { size: 10.5, anchor: 'middle', weight: '650' }));
  body.push(cap(260, 116, 'rank0 在跑，等 rank1', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(116, 148, '已拿 1，还缺 1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(260, 148, '已拿 1，还缺 1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 116 168 H 260"/>`);
  body.push(arrowHead(116, 168, -1, 0));
  body.push(arrowHead(260, 168, 1, 0));
  body.push(cap(188, 186, '互相等：没有空卡，谁也不释放', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(zone({ x: 368, y: 46, w: 316, h: 152, label: '死锁的充要条件' }));
  body.push(cap(384, 82, '已占的卡 + 空闲 = 池容量（守恒，式 1）', { size: 9.5 }));
  body.push(cap(384, 104, '能死锁 ⟺ Σ(每作业需求−1) ≥ 池容量（式 2）', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 126, '见证：1+1 = 2 ≥ 2 ✓ 各持 1 卡填满池', { size: 9 }));
  body.push(cap(384, 148, '反例：池 3 卡、两作业各要 2 → Σ=2 < 3', { size: 9 }));
  body.push(cap(384, 164, '空卡必被分走 → 凑齐完成，不死锁（旧构造纠正）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 186, '空闲 0 · 有效利用率 0 · 等待没有上界', { mono: true, size: 9 }));

  body.push(gradCard(UID, 'ok', 36, 222, 300, 52, '#a9bfa9'));
  body.push(cap(186, 244, 'gang 不变式：要么 0 张、要么全部', { size: 11.5, anchor: 'middle', weight: '650' }));
  body.push(cap(186, 262, '部分分配永不持有资源（式 3）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 222, 316, 52, '#aebcd2'));
  body.push(cap(526, 244, '命题 2：gang 消除死锁', { size: 11.5, anchor: 'middle', weight: '650' }));
  body.push(cap(526, 262, '占卡的作业必完整 → 终将释放（反证）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge([336, 248], [368, 248], { pulse: true, strong: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'g' }));
  body.push(arrowHead(368, 248, 1, 0));

  body.push(cap(36, 296, 'gang 串行化：池 2 卡、每作业跑 5 → 完成时刻 5 与 10，总时长 10，运行期间利用率 1', { size: 9.5 }));
  body.push(cap(140, 326, '时间', { size: 9, anchor: 'end' }));
  body.push(timeline({
    x: 150, y: 322, w: 480,
    ticks: [{ x: 150, label: '0' }, { x: 390, label: '5' }, { x: 630, label: '10' }],
    spans: [{ x1: 150, x2: 390, tone: 'ink', label: '作业A（2 卡）' }, { x1: 390, x2: 630, tone: 'seal', label: '作业B（2 卡）' }],
  }));

  body.push(cap(36, 360, '碎片空闲（式 4）：池 20 卡、作业要 16 → 剩 4 卡（20%）；池 3 卡、作业要 2 → 剩 1 卡（33.3%）', { mono: true, size: 9.5 }));
  body.push(sealCallout(36, 372, 648, '免死锁 ≠ 免饥饿（命题 3）：池 4 卡，大作业要 4 张，小作业流不断占卡 → 大作业可能永远排不上；解法归 2.2', 9.5));

  return scene(720, 410, body, { label: 'gang 死锁见证：两张卡被两作业各持一个 rank 互等，能死锁当且仅当 Σ(需求−1)≥池容量；gang 不变式要么0要么全部消除死锁，串行化总时长10，代价是碎片空闲与排队' }).svg();
}

/* ============================================================
 * 2.1 §3（afterHeading）— K8S 原生 gang：三层链 + 两步机制 + 三边界
 * ============================================================ */
function nativeGangChain() {
  const UID = 'c2i';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, 'K8S v1.37 原生 gang：把 all-or-nothing 标准化进上游 API，但 beta 默认关、能力不全', { size: 12, color: 'var(--ink-soft)' }));

  // 三层链
  const w = node({ id: 'w', x: 36, y: 52, w: 180, h: 52, role: 'proj', title: 'Workload', sub: '策略模板（含 PodGroupTemplate）', titleSize: 12, subSize: 8 });
  const pg = node({ id: 'pg', x: 270, y: 52, w: 180, h: 52, role: 'cache', title: 'PodGroup', sub: '运行时实例 · minCount', titleSize: 12, subSize: 8.5 });
  const pod = node({ id: 'pod', x: 504, y: 52, w: 180, h: 52, role: 'data', title: 'Pod', sub: 'schedulingGroup.podGroupName', mono: true, titleSize: 12, subSize: 7.5 });
  nodes.push(w, pg, pod); body.push(w.svg, pg.svg, pod.svg);
  body.push(edge(w, pg, { nodes, pulse: true, dur: 1.2, delay: 0, uid: UID, eid: '0' }));
  body.push(arrowHead(pg.left[0], pg.left[1], 1, 0));
  body.push(edge(pg, pod, { nodes, pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: '1' }));
  body.push(arrowHead(pod.left[0], pod.left[1], 1, 0));
  body.push(cap(360, 122, 'API scheduling.k8s.io/v1beta1 · gang 最小成员写在 schedulingPolicy.gang.minCount', { mono: true, size: 9, anchor: 'middle' }));

  // 两步机制
  body.push(gradCard(UID, 'warm', 36, 140, 316, 64, '#cbb98d'));
  body.push(cap(52, 162, '第一步 · PreEnqueue 持住 Pod', { size: 11, weight: '650' }));
  body.push(cap(52, 182, '直到 quorum 满足：PodGroup 存在', { size: 9 }));
  body.push(cap(52, 196, '且已创建 Pod 数 ≥ minCount', { size: 9 }));
  body.push(gradCard(UID, 'ok', 368, 140, 316, 64, '#a9bfa9'));
  body.push(cap(384, 162, '第二步 · 整组快照 → 原子决策', { size: 11, weight: '650' }));
  body.push(cap(384, 182, '满足 minCount 才 bind；否则整组', { size: 9 }));
  body.push(cap(384, 196, 'unschedulable + workload-aware 抢占', { size: 9 }));
  body.push(edge([352, 172], [368, 172], { pulse: true, dur: 1.2, delay: 0.8, uid: UID, eid: '2' }));
  body.push(arrowHead(368, 172, 1, 0));

  // 三边界
  body.push(cap(36, 232, '选型边界（三条，缺一会误判）：', { size: 10, color: 'var(--ink-soft)' }));
  const bounds = [
    ['beta 默认关', '不开 GenericWorkload gate', '就没有原生 gang'],
    ['内置集成窄', '只有 Job controller 遵循', 'Training Operator/Ray 各自接线'],
    ['能力不全', '无队列/配额/cohort 借用', '无公平共享/多集群'],
  ];
  bounds.forEach(([t, s1, s2], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'bad', x, 244, 204, 64, '#cf9d92', 8));
    body.push(cap(x + 14, 266, t, { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
    body.push(cap(x + 14, 284, s1, { size: 8 }));
    body.push(cap(x + 14, 298, s2, { size: 8 }));
  });

  body.push(sunkPanel(36, 316, 648, '生产主流仍是 Volcano / Kueue：原生 gang 只解决整组准入，多租户批平台靠它们', 10));
  body.push(cap(36, 360, '多级 gang 由 CompositePodGroup 承载（alpha v1.37，quorum 自底向上）；拓扑放置 TopologyAwareWorkloadScheduling 是 alpha v1.36（详 2.3）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 378, body, { label: 'K8S 原生 gang 三层链 Workload→PodGroup→Pod，PreEnqueue 持住 Pod 到 quorum 满足再整组原子决策；三边界 beta 默认关、集成窄、能力不全，生产仍靠 Volcano/Kueue' }).svg();
}

/* ============================================================
 * 2.1 §4（block 1）— Volcano 会话循环：actions 五阶段 × plugins
 * ============================================================ */
function volcanoSessionLoop() {
  const UID = 'c2b';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['cool', '#eef1f4', '#e2e7ec'], ['warm', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['data', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, 'Volcano v1.16.1 会话式调度：actions 是调度阶段、plugins 是算法细节——两层别混', { size: 12, color: 'var(--ink-soft)' }));

  const vc = node({ id: 'vc', x: 36, y: 48, w: 120, h: 40, role: 'plain', title: 'vcctl', mono: true, titleSize: 12 });
  const ad = node({ id: 'ad', x: 196, y: 48, w: 160, h: 40, role: 'op', title: 'admission', sub: 'webhook 校验', titleSize: 11, subSize: 8 });
  const cm = node({ id: 'cm', x: 396, y: 48, w: 288, h: 40, role: 'proj', title: 'controllermanager', sub: 'Queue / PodGroup / VCJob 生命周期', titleSize: 11, subSize: 8 });
  nodes.push(vc, ad, cm); body.push(vc.svg, ad.svg, cm.svg);
  body.push(edge(vc, ad, { nodes, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: '0' }));
  body.push(arrowHead(ad.left[0], ad.left[1], 1, 0));
  body.push(edge(ad, cm, { nodes, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: '1' }));
  body.push(arrowHead(cm.left[0], cm.left[1], 1, 0));

  body.push(zone({ x: 36, y: 116, w: 648, h: 216, label: 'scheduler（每会话）' }));
  body.push(edge(cm, [540, 116], { nodes, portFrom: cm.bottom, pulse: true, dur: 1.0, delay: 0.5, uid: UID, eid: '2' }));
  body.push(arrowHead(540, 116, 0, 1));

  const op = node({ id: 'op', x: 52, y: 146, w: 180, h: 40, role: 'norm', title: 'open session', sub: 'snapshot 集群状态', titleSize: 11, subSize: 8 });
  nodes.push(op); body.push(op.svg);

  const acts = [
    ['a0', 'enqueue', 'pending→inqueue', 'ok'],
    ['a1', 'allocate', '预测+优化选节点 bind', 'warm'],
    ['a2', 'preempt', '同队列内高优抢低优', 'bad'],
    ['a3', 'reclaim', '跨队列回收超 deserved', 'bad'],
    ['a4', 'backfill', '回填 pending 任务', 'cool'],
  ].map(([id, title, sub, g], i) => {
    const x = 52 + i * 122;
    body.push(gradCard(UID, g, x, 204, 112, 44, g === 'bad' ? '#cf9d92' : g === 'ok' ? '#a9bfa9' : g === 'warm' ? '#cbb98d' : '#aebcd2', 8));
    body.push(cap(x + 56, 222, title, { mono: true, size: 10.5, anchor: 'middle', weight: '650' }));
    body.push(cap(x + 56, 238, sub, { size: 7, anchor: 'middle', color: 'var(--ink-faint)' }));
    return { id, x, y: 204, w: 112, h: 44, left: [x, 226], right: [x + 112, 226], top: [x + 56, 204], bottom: [x + 56, 248] };
  });
  body.push(edge(op, acts[0], { nodes, portFrom: op.bottom, portTo: acts[0].top, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'o' }));
  body.push(arrowHead(acts[0].top[0], acts[0].top[1], 0, 1));
  for (let i = 0; i < 4; i++) {
    const dash = i === 1 || i === 2; // preempt/reclaim 需显式加入默认配置
    body.push(edge(acts[i], acts[i + 1], { nodes, dash, pulse: true, dur: 1.0, delay: 0.8 + i * 0.2, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(acts[i + 1].left[0], acts[i + 1].left[1], 1, 0));
  }

  body.push(gradCard(UID, 'data', 52, 268, 600, 40, '#9fb0c6', 8));
  body.push(cap(352, 284, 'plugins 提供算法细节（tiers 分层）：gang / drf / priority / predicates / nodeorder / proportion / binpack …', { size: 9, anchor: 'middle' }));
  body.push(cap(352, 300, '26 个注册 plugin（factory.go L25-50）+ util 辅助 = 27 子目录 · 没有 share plugin', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge(acts[1], [230, 268], { nodes, portFrom: acts[1].bottom, dash: true, arrow: false, uid: UID, eid: 'p' }));
  body.push(cap(660, 262, 'gang plugin 查 minMember（不变式 3 实现侧）', { size: 8, anchor: 'end' }));
  body.push(cap(52, 322, '默认 actions："enqueue, allocate, backfill" —— preempt/reclaim 需显式加入才生效', { size: 8.5 }));
  body.push(cap(652, 322, 'close session → 下一会话', { mono: true, size: 8.5, anchor: 'end' }));

  body.push(cap(36, 356, 'PodGroup（scheduling.volcano.sh/v1beta1）：minMember=16 · minResources 16 GPU · subGroupPolicy 二级 gang（自 v1.14）', { mono: true, size: 9.5 }));
  body.push(cap(36, 374, 'gang plugin ready 计数：Binding/Bound/Running/Allocated/Succeed/Pipelined；不足则 evict/回收', { size: 9.5 }));
  body.push(sealCallout(36, 384, 648, 'enqueue gate 拦截 → 无 pending Pod → reclaim/preempt 无 Pod 可操作：排查「抢不到资源」先看 enqueue 再看配置', 9.5));
  body.push(cap(36, 424, '集成硬分界：Volcano 替换调度循环 · Koordinator 走 framework 插件（7.1）· Kueue 走 admission gate（2.2）· 原生 gang beta 默认关', { size: 9.5 }));

  return scene(720, 440, body, { label: 'Volcano 架构与会话循环：vcctl 经 admission 到 controllermanager，scheduler 每会话 open snapshot 后按序执行 enqueue allocate preempt reclaim backfill 五个 actions，26 个注册 plugins 提供算法细节，close session' }).svg();
}

/* ============================================================
 * 2.2 §1（afterHeading）— 配额层级：两道 gate + 五对象链
 * ============================================================ */
function quotaHierarchy() {
  const UID = 'c2j';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['data', '#e9edf2', '#d9e1ea']]));

  body.push(cap(36, 26, '配额分两道 gate：ResourceQuota 管「能不能创建」，ClusterQueue 管「能不能拿到配额运行」', { size: 12, color: 'var(--ink-soft)' }));

  // 两道 gate 对比
  body.push(gradCard(UID, 'warm', 36, 48, 316, 60, '#cbb98d'));
  body.push(cap(52, 70, '创建时 gate · namespace ResourceQuota', { size: 11, weight: '650' }));
  body.push(cap(52, 90, '这个 namespace 还能不能创建 Pod；不懂借用、不懂公平', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'ok', 368, 48, 316, 60, '#a9bfa9'));
  body.push(cap(384, 70, '调度时 gate · ClusterQueue', { size: 11, weight: '650' }));
  body.push(cap(384, 90, '这个作业能不能拿到配额运行；不阻止创建、只 gate 准入', { size: 8.5, color: 'var(--ink-faint)' }));

  // Kueue 链
  body.push(cap(36, 138, 'Kueue 侧自底向上是一条链：', { size: 10, color: 'var(--ink-soft)' }));
  const chain = [
    ['rq', 'ResourceQuota', '创建 gate', 'warm'],
    ['lq', 'LocalQueue', 'namespaced 提交入口', 'cool'],
    ['cq', 'ClusterQueue', 'cluster 级资源池', 'ok'],
    ['co', 'Cohort', '借用组（CohortTree）', 'data'],
  ].map(([id, t, s, g], i) => {
    const x = 36 + i * 162;
    body.push(gradCard(UID, g, x, 150, 150, 52, g === 'warm' ? '#cbb98d' : g === 'ok' ? '#a9bfa9' : g === 'data' ? '#9fb0c6' : '#aebcd2', 8));
    body.push(cap(x + 75, 172, t, { size: 10.5, anchor: 'middle', weight: '650' }));
    body.push(cap(x + 75, 190, s, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
    return { id, x, y: 150, w: 150, h: 52, left: [x, 176], right: [x + 150, 176] };
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(chain[i], chain[i + 1], { nodes, pulse: true, dur: 1.1, delay: 0.3 + i * 0.3, uid: UID, eid: `l${i}` }));
    body.push(arrowHead(chain[i + 1].left[0], chain[i + 1].left[1], 1, 0));
  }
  body.push(cap(36, 224, 'Volcano 侧对应：PodGroup 通过 spec.queue 挂到 Queue（PodGroup 集合 + 资源划分单位）', { size: 9.5 }));

  // Workload podSet 配额
  body.push(gradCard(UID, 'cool', 36, 240, 648, 56, '#aebcd2'));
  body.push(cap(52, 262, 'Workload 配额需求按 podSet 逐项累加（16 rank 训练作业例）：', { size: 10.5, weight: '650' }));
  body.push(cap(52, 282, 'leader count=1 × 1 GPU + worker count=15 × 1 GPU = 16 GPU；全部 podSet 一次性预留才 unsuspend', { mono: true, size: 9 }));
  body.push(cap(36, 318, '五对象：Workload（准入单位）· LocalQueue（入口）· ClusterQueue（资源池 + flavors）· ResourceFlavor（节点子集）· Cohort（借用组）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 336, 'API 统一 kueue.x-k8s.io/v1beta2；Cohort CRD 与 LendingLimit 均 GA v0.17；Partial Admission 须显式开启才允许缩容准入', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 352, body, { label: '配额两道 gate：ResourceQuota 管创建、ClusterQueue 管准入；Kueue 链 ResourceQuota→LocalQueue→ClusterQueue→Cohort，Workload 按 podSet 累加配额 16 GPU 一次性预留' }).svg();
}

/* ============================================================
 * 2.2 §2（afterHeading）— Volcano 三级份额 + proportion/capacity
 * ============================================================ */
function volcanoQueueTiers() {
  const UID = 'c2k';
  const body = [];
  body.push(gradDefs(UID, [['g', '#ecf2ec', '#dfe9df'], ['d', '#f7edde', '#f0e1c8'], ['c', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'Volcano Queue 三级份额：guarantee 保底 ≤ deserved 期望 ≤ capability 硬上限', { size: 12, color: 'var(--ink-soft)' }));

  // 三级生长条（左名/右值双栏）
  const tiers = [
    ['guarantee 保底', 4, 'g', '预留量，他队不可用', '4 卡'],
    ['deserved 期望', 8, 'd', '超出部分可被他队 reclaim', '8 卡'],
    ['capability 硬上限', 12, 'c', '未设 = 集群总量 − 他队 guarantee', '12 卡'],
  ];
  tiers.forEach(([name, v, g, desc, val], i) => {
    const y = 56 + i * 50;
    body.push(cap(180, y + 15, name, { size: 10.5, anchor: 'end', weight: '650' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.3).toFixed(1)}" x="190" y="${y}" width="${v * 26}" height="22" rx="4" fill="url(#${UID}-${g})" stroke="${g === 'g' ? '#a9bfa9' : g === 'd' ? '#cbb98d' : '#cf9d92'}" stroke-width="1"/>`);
    body.push(cap(190 + v * 26 + 10, y + 15, val, { mono: true, size: 10, weight: '650' }));
    body.push(cap(190, y + 36, desc, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 222, '反例：把 deserved 当硬上限——deserved 之上的资源可被 reclaim，不是保证', { size: 9.5, color: 'var(--seal-deep)' }));

  // realCapability 算例
  body.push(sunkPanel(36, 234, 648, 'realCapability：集群 16 卡 − 他队 guarantee 4 = 12 卡（硬上限随他队预留自动收缩）', 10));

  // proportion vs capacity
  body.push(gradCard(UID, 'cool', 36, 276, 316, 76, '#aebcd2'));
  body.push(cap(52, 298, 'proportion：按 weight 比例自动算', { size: 10.5, weight: '650' }));
  body.push(cap(52, 318, 'deserved_i = w_i / Σw × 集群总量（式 1）', { mono: true, size: 9 }));
  body.push(cap(52, 336, 'weight 1:3、16 卡 → deserved 4 与 12；随伸缩重算', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'd', 368, 276, 316, 76, '#cbb98d'));
  body.push(cap(384, 298, 'capacity：按资源类型显式配标量', { size: 10.5, weight: '650' }));
  body.push(cap(384, 318, '异构友好：A100 按 1:3、V100 按 1:1 各配各的', { size: 8.5 }));
  body.push(cap(384, 336, 'v1.9 引入、v1.10.0 起默认；与 proportion 互斥', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealCallout(36, 366, 648, 'capacity 与 proportion 互斥不能同用；reclaim 跨队列回收超 deserved，preempt 同队列内高优抢低优（2.1 §4）', 9.5));

  return scene(720, 404, body, { label: 'Volcano Queue 三级 guarantee4≤deserved8≤capability12 生长条，realCapability=16−4=12；proportion 按 weight 比例、capacity 按资源标量，两者互斥' }).svg();
}

/* ============================================================
 * 2.2 §3（block 0）— Kueue cohort 借用两阶段：两端上限 + 守恒
 * ============================================================ */
function cohortBorrowTwoPhase() {
  const UID = 'c2c';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['a', '#eef1f4', '#e2e7ec'], ['b', '#f7edde', '#f0e1c8'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'Kueue cohort 借用两阶段：lendingLimit 卡借出端、borrowingLimit 卡借入端——借用零和，总量 16 不变', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 46, w: 648, h: 182, label: 'cohort team-ab（16 GPU = nominal 8 + 8）· API kueue.x-k8s.io/v1beta2' }));
  body.push(gradCard(UID, 'a', 52, 82, 280, 64, '#aebcd2'));
  body.push(cap(68, 104, 'team-a-cq · nominal 8', { size: 12, weight: '650' }));
  body.push(cap(68, 124, 'lendingLimit ℓ_A = 2（最多借出 2，留 6 给自己）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'b', 388, 82, 280, 64, '#cbb98d'));
  body.push(cap(404, 104, 'team-b-cq · nominal 8', { size: 12, weight: '650' }));
  body.push(cap(404, 124, 'borrowingLimit b_B = 4（最多借入 4）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(edge([332, 114], [388, 114], { pulse: true, strong: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(388, 114, 1, 0));
  body.push(cap(360, 106, '借 2', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 170, '阶段一：A 闲（a_A = 0）', { mono: true, size: 9 }));
  body.push(cap(52, 188, 'B 可借 = min(b_B, min(ℓ_A, 8−a_A)) = min(4, 2) = 2', { mono: true, size: 9 }));
  body.push(cap(52, 206, 'a_B = 8 + 2 = 10（不是 12——ℓ_A 替 A 保留 6 卡）', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));

  body.push(gradCard(UID, 'ok', 36, 250, 300, 56, '#a9bfa9'));
  body.push(cap(186, 272, '阶段二：A 提交 6 卡作业', { size: 11.5, anchor: 'middle', weight: '650' }));
  body.push(cap(186, 292, '自有可用 8 − 2 = 6 → a_A = 6', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 250, 316, 56, '#cf9d92'));
  body.push(cap(526, 272, 'Σa = 6 + 10 = 16 = 总 nominal 饱和', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(526, 292, 'A 直接准入 · 无需 reclaim（式 2 硬约束）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(edge([336, 278], [368, 278], { pulse: true, dur: 1.3, delay: 1.0, uid: UID, eid: 'c' }));
  body.push(arrowHead(368, 278, 1, 0));

  body.push(cap(36, 330, '对照：ℓ_A 未设 → B 借 min(4, 8) = 4、准入 12；A 的 6 卡作业使 12 + 6 = 18 > 16，被守恒式 (2) 挡住', { size: 9.5 }));
  const r1 = node({ id: 'r1', x: 36, y: 350, w: 220, h: 40, role: 'op', title: 'A 须 reclaim 2 卡', sub: 'reclaimWithinCohort', titleSize: 10.5, subSize: 8 });
  const r2 = node({ id: 'r2', x: 296, y: 350, w: 180, h: 40, role: 'data', title: 'B：12 → 10', mono: true, titleSize: 12 });
  const r3 = node({ id: 'r3', x: 516, y: 350, w: 168, h: 40, role: 'norm', title: 'A 准入 6 · Σa = 16', titleSize: 10.5 });
  nodes.push(r1, r2, r3); body.push(r1.svg, r2.svg, r3.svg);
  body.push(edge(r1, r2, { nodes, pulse: true, dur: 1.2, delay: 1.4, uid: UID, eid: 'r1' }));
  body.push(arrowHead(r2.left[0], r2.left[1], 1, 0));
  body.push(edge(r2, r3, { nodes, pulse: true, dur: 1.2, delay: 1.8, uid: UID, eid: 'r2' }));
  body.push(arrowHead(r3.left[0], r3.left[1], 1, 0));

  body.push(cap(36, 412, '官方 CPU 例：team-a 9 / team-b 12 同 cohort，ℓ_B=1 → a 最多 9+1=10；b_A=1 → 同 10；均未设 → 21（机制锚，不与 GPU 算例混算）', { size: 9.5 }));
  body.push(sealCallout(36, 424, 648, 'lendingLimit 是准入时上限非状态不变式；借出方 nominal 靠准入排序 + reclaim 保障；ℓ=0 禁借用（推论）', 9.5));

  return scene(720, 462, body, { label: 'cohort 借用两阶段：A lendingLimit 2 使 B 最多准入 10 而非 12，阶段二 A 自有 6 卡直接准入 Σa=16 守恒饱和；若未设 lendingLimit B 准入 12，A 须 reclaim 2 卡才能准入' }).svg();
}

/* ============================================================
 * 2.2 §4（afterHeading）— 整组抢占 vs 逐 Pod 搁浅
 * ============================================================ */
function gangPreemptionStranding() {
  const UID = 'c2d';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '抢占粒度是硬指标：逐 Pod 抢 gang 作业会搁浅 (k−1)/k 的卡——整组抢占维持要么 0 要么全部', { size: 12, color: 'var(--ink-soft)' }));

  // 左：逐 Pod 抢占 k=8 驱逐 1
  body.push(zone({ x: 36, y: 46, w: 316, h: 172, label: '逐 Pod 抢占（原生 kube-scheduler）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 52 + c * 70, y = 78 + r * 36;
    body.push(gradCard(UID, k === 0 ? 'bad' : 'cool', x, y, 64, 30, k === 0 ? '#cf9d92' : '#aebcd2', 6));
    body.push(cap(x + 32, y + 19, k === 0 ? 'rank0 驱逐' : `rank${k}`, { mono: true, size: 7.5, anchor: 'middle', color: k === 0 ? 'var(--seal-deep)' : undefined }));
  }
  body.push(cap(52, 164, '剩 7 卡被占但作业不完整 → 跑不动', { size: 8.5 }));
  body.push(cap(52, 182, '搁浅 7/8 = 87.5% · k=2 搁浅 50%', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 200, '重建要 60s → 7×60 = 420 GPU·s 白等', { mono: true, size: 8.5 }));

  // 右：整组抢占
  body.push(zone({ x: 368, y: 46, w: 316, h: 172, label: '整组抢占（Kueue Workload 粒度）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 384 + c * 70, y = 78 + r * 36;
    body.push(gradCard(UID, 'ok', x, y, 64, 30, '#a9bfa9', 6));
    body.push(cap(x + 32, y + 19, `rank${k}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(384, 164, '整组驱逐 → 持有从 k 到 0 · k 卡一次性释放', { size: 8.5 }));
  body.push(cap(384, 182, '天然 gang 一致（命题 2）', { size: 9, weight: '650' }));
  body.push(cap(384, 200, 'Volcano：gang plugin 回滚跌破 minMember 的组', { size: 8 }));

  // 释放过程
  body.push(cap(36, 246, '释放过程：B（优先级 1000）需 8 卡，A（优先级 100）持 12（nominal 8 + 借 4），cohort 空闲 16 − 12 = 4', { size: 9.5 }));
  const q1 = node({ id: 'q1', x: 36, y: 270, w: 200, h: 44, role: 'attn', title: 'reclaimWithinCohort=Any', sub: '从超 nominal 的 A 回收 4 卡', titleSize: 9.5, subSize: 8 });
  const q2 = node({ id: 'q2', x: 276, y: 270, w: 160, h: 44, role: 'data', title: 'A：12 → 8', mono: true, titleSize: 12 });
  const q3 = node({ id: 'q3', x: 476, y: 270, w: 208, h: 44, role: 'norm', title: 'B 准入 8 · Σa = 16 守恒', sub: '整组释放 4 卡 · 无搁浅', titleSize: 10.5, subSize: 8 });
  nodes.push(q1, q2, q3); body.push(q1.svg, q2.svg, q3.svg);
  body.push(edge(q1, q2, { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: '1' }));
  body.push(arrowHead(q2.left[0], q2.left[1], 1, 0));
  body.push(edge(q2, q3, { nodes, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: '2' }));
  body.push(arrowHead(q3.left[0], q3.left[1], 1, 0));

  body.push(cap(36, 342, '三平台粒度：Kueue Workload（整个准入单位）· Volcano task 驱逐 + gang 回滚（净效果整组）· 原生逐 Pod 须 workload-aware', { size: 9.5 }));
  body.push(sealCallout(36, 354, 648, '抢占是吞吐/公平工具非延迟工具：grace 30s + 重排队 + 重启分钟级——在线 serving 靠 PDB + 优先级保护避免被抢', 9.5));
  body.push(cap(36, 394, 'grace 窗口勿混：terminationGracePeriodSeconds 30s（平台驱逐缓冲）vs DeepInfer 1 min（serving 迁移缓冲，inference 8.5）', { size: 9.5 }));

  return scene(720, 410, body, { label: '抢占粒度对比：逐 Pod 从 k=8 gang 作业驱逐 1 个 Pod 搁浅 7/8 即 87.5%、420 GPU·s；整组抢占一次性释放 k 卡无搁浅；reclaim 4 卡使 B 准入 8、Σa=16 守恒' }).svg();
}

/* ============================================================
 * 2.3 §2（block 0）— fabric/rail：域内 NVLink vs 跨机 NIC
 * ============================================================ */
function fabricRailRecap() {
  const UID = 'c2e';
  const body = [];
  body.push(gradDefs(UID, [['node', '#fbf7ef', '#f4ecdd'], ['gpu', '#f8ebe6', '#f1d8cf'], ['nic', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '放置的输入：域内 NVLink 有效 370.8 GB/s vs 跨机 NIC 50 GB/s——按有效带宽差 7.4 倍（raw 9 倍）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 50, w: 280, h: 172, label: '节点 A（NVLink 域，8 GPU 全互连）' }));
  body.push(zone({ x: 404, y: 50, w: 280, h: 172, label: '节点 B（NVLink 域）' }));
  for (let k = 0; k < 4; k++) {
    const y = 80 + k * 30;
    body.push(gradCard(UID, 'gpu', 52, y, 140, 24, '#cf9d92', 6));
    body.push(cap(122, y + 16, `GPU${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(gradCard(UID, 'nic', 202, y, 80, 24, '#aebcd2', 6));
    body.push(cap(242, y + 16, `NIC${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="192" y1="${y + 12}" x2="202" y2="${y + 12}"/>`);
    body.push(gradCard(UID, 'nic', 420, y, 80, 24, '#aebcd2', 6));
    body.push(cap(460, y + 16, `NIC${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(gradCard(UID, 'gpu', 510, y, 140, 24, '#cf9d92', 6));
    body.push(cap(580, y + 16, `GPU${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="500" y1="${y + 12}" x2="510" y2="${y + 12}"/>`);
  }
  // 跨机同号 rail（rail 0 / rail 3 两条示例边）
  [[92, 0.4, 'rail 0 leaf', 84], [182, 0.8, 'rail 3 leaf', 174]].forEach(([y, delay, lab, ly]) => {
    body.push(`<path class="dia-edge strong" d="M 282 ${y} H 420"/>`);
    body.push(easePulse(`M 282 ${y} H 420`, delay, 1.6));
    body.push(arrowHead(420, y, 1, 0));
    body.push(cap(351, ly, lab, { size: 8, anchor: 'middle' }));
  });
  body.push(cap(351, 126, '同号 rail 跨机', { size: 9, anchor: 'middle' }));
  body.push(cap(351, 142, '1 交换跳', { size: 9, anchor: 'middle' }));
  body.push(cap(351, 206, '50 GB/s/NIC', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(176, 236, '域内走 NVSwitch：有效 370.8 GB/s（18 links × 20.6）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(176, 252, '8 GPU 经 4 颗 NVSwitch 全互连成单域（示意 4 对）', { size: 8, anchor: 'middle' }));
  body.push(cap(544, 236, '节点出口 8×50 = 400 GB/s', { size: 8.5, anchor: 'middle' }));
  body.push(cap(544, 252, '每 GPU 一张 NIC 各挂独立 rail', { size: 8, anchor: 'middle' }));

  // 带宽比值生长条
  body.push(cap(36, 282, '每字节时间 β（放置目标系数来源）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(cap(180, 303, '域内 β_in', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="190" y="292" width="40" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(238, 303, '1/370.8 s/GB', { mono: true, size: 9 }));
  body.push(cap(180, 325, '跨机 β_out', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="190" y="314" width="296" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(494, 325, '1/50 s/GB（7.4×）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 356, '收敛比 r_sub = 1 全二分也抹不平数量级差——跨机流量必下 NIC 过交换机；rail 对齐要求每节点 rank 占连续本地 GPU 编号', { size: 9.5 }));
  body.push(cap(36, 374, '系数来源 gpu 7.2/10.1（取结论不重推）；域内注入 8×450 = 3600 GB/s vs 出口 400 仍 9 倍', { size: 9.5 }));

  return scene(720, 390, body, { label: 'fabric 输入：两节点各 8 GPU 经 NVSwitch 全互连，每 GPU 一张 NIC 挂独立 rail，跨机同号 rail 一跳 50 GB/s；域内有效 370.8 对跨机 50 得 7.4 倍，放置目标系数来源' }).svg();
}

/* ============================================================
 * 2.3 §3（afterHeading）— 拓扑对象：Kueue levels vs Volcano tier 树
 * ============================================================ */
function topologyObjects() {
  const UID = 'c2l';
  const body = [];
  body.push(gradDefs(UID, [['block', '#e9edf2', '#d9e1ea'], ['rack', '#eef1f4', '#e2e7ec'], ['host', '#f7edde', '#f0e1c8'], ['tier', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 26, '把拓扑域建模成平台对象：Kueue 用节点 label 层级，Volcano 用树形性能域', { size: 12, color: 'var(--ink-soft)' }));

  // 左：Kueue Topology levels（粗→细）
  body.push(zone({ x: 36, y: 46, w: 316, h: 200, label: 'Kueue Topology CRD · levels 从粗到细' }));
  const levels = [['block', 'block（最粗）', 'cloud.provider.com/topology-block', 280], ['rack', 'rack（中）', 'cloud.provider.com/topology-rack', 240], ['host', 'host（仅最低级）', 'kubernetes.io/hostname', 200]];
  levels.forEach(([g, name, label, w], i) => {
    const x = 52 + i * 18, y = 80 + i * 52;
    body.push(gradCard(UID, g, x, y, w, 42, g === 'host' ? '#cbb98d' : '#aebcd2', 8));
    body.push(cap(x + 14, y + 18, name, { size: 10.5, weight: '650' }));
    body.push(cap(x + 14, y + 34, label, { mono: true, size: 7.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(52, 238, 'ResourceFlavor.topologyName 引用；label 值可跨级重名，按层级路径区分', { size: 8, color: 'var(--ink-faint)' }));

  // 右：Volcano HyperNode tier 树
  body.push(zone({ x: 368, y: 46, w: 316, h: 200, label: 'Volcano HyperNode CRD · tier 越低越快' }));
  body.push(gradCard(UID, 'tier', 468, 78, 120, 34, '#cf9d92', 8));
  body.push(cap(528, 99, 'tier 2（根）', { size: 10, anchor: 'middle', weight: '650' }));
  [[404, 'tier 1'], [532, 'tier 1']].forEach(([x, t]) => {
    body.push(gradCard(UID, 'host', x, 138, 110, 32, '#cbb98d', 8));
    body.push(cap(x + 55, 158, t, { size: 9.5, anchor: 'middle' }));
    body.push(`<path class="dia-edge" d="M 528 112 L ${x + 55} 138"/>`);
  });
  [[388, 'Node'], [444, 'Node'], [516, 'Node'], [572, 'Node']].forEach(([x, t]) => {
    body.push(gradCard(UID, 'ok', x, 192, 52, 28, '#a9bfa9', 6));
    body.push(cap(x + 26, 204, t, { size: 8, anchor: 'middle' }));
    body.push(cap(x + 26, 216, 'tier 0', { size: 7, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(`<path class="dia-edge" d="M 459 170 L 414 192"/>`);
  body.push(`<path class="dia-edge" d="M 459 170 L 470 192"/>`);
  body.push(`<path class="dia-edge" d="M 587 170 L 542 192"/>`);
  body.push(`<path class="dia-edge" d="M 587 170 L 598 192"/>`);
  body.push(cap(384, 238, 'members type=Node/HyperNode；自动发现接 UFM(IB)/label，RoCE 暂不支持', { size: 8, color: 'var(--ink-faint)' }));

  // 约束粒度对照
  body.push(cap(36, 274, '约束粒度与域内优先：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'block', 36, 286, 316, 60, '#9fb0c6', 8));
  body.push(cap(52, 306, 'Kueue TAS 注解（PodSet 级）', { size: 10, weight: '650' }));
  body.push(cap(52, 324, 'required 必须同域 · preferred 逐级向上回退', { size: 8.5 }));
  body.push(cap(52, 338, 'unconstrained 只管放得下（填缝降碎片）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'tier', 368, 286, 316, 60, '#cf9d92', 8));
  body.push(cap(384, 306, 'Volcano networkTopology（Job/PodGroup 级）', { size: 9.5, weight: '650' }));
  body.push(cap(384, 324, 'hard + highestTierAllowed: 2 → 只落 tier ≤ 2', { size: 8.5 }));
  body.push(cap(384, 338, 'soft 尽力同域；tier 越低打分越高', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(cap(36, 368, '成熟度：Kueue TAS beta since v0.14 默认开非 GA；Volcano network-topology v1.12 alpha；K8S 原生 TopologyAwareWorkloadScheduling alpha v1.36', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 384, body, { label: '拓扑对象建模：Kueue Topology levels block/rack/host 层级，Volcano HyperNode tier 树自叶向根递增（叶 Node=tier 0 最快、根 tier 2）；约束粒度 Kueue 注解 required/preferred/unconstrained 对 Volcano hard/soft' }).svg();
}

/* ============================================================
 * 2.3 §4（afterHeading）— 放置目标函数：通信图 → 槽，sum vs max
 * ============================================================ */
function placementObjective() {
  const UID = 'c2m';
  const body = [];
  body.push(gradDefs(UID, [['in', '#ecf2ec', '#dfe9df'], ['out', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '放置目标：每条通信边按两槽的拓扑关系取每字节代价，跨机边比域内边贵 7.4 倍', { size: 12, color: 'var(--ink-soft)' }));

  // 通信图 → 槽映射
  body.push(cap(36, 52, '作业通信图 G=(V,E)，放置 π 把 rank 映到 GPU 槽：', { size: 10, color: 'var(--ink-soft)' }));
  const ranks = [['r0', 60], ['r1', 150], ['r2', 240], ['r3', 330]];
  ranks.forEach(([t, x]) => {
    body.push(gradCard(UID, 'cool', x, 64, 64, 32, '#aebcd2', 8));
    body.push(cap(x + 32, 84, t, { mono: true, size: 10, anchor: 'middle' }));
  });
  for (let i = 0; i < 3; i++) body.push(`<line class="dia-edge strong" x1="${ranks[i][1] + 64}" y1="80" x2="${ranks[i + 1][1]}" y2="80"/>`);
  body.push(cap(430, 84, '边流量 V_e（字节）', { size: 9.5 }));

  // 两种边代价
  body.push(gradCard(UID, 'in', 36, 116, 316, 56, '#a9bfa9'));
  body.push(cap(52, 138, '同 NVLink 域：β_in = 1/370.8 s/GB', { mono: true, size: 10.5, weight: '650' }));
  body.push(cap(52, 158, '环边走 NVSwitch，快', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'out', 368, 116, 316, 56, '#cf9d92'));
  body.push(cap(384, 138, '跨机：β_out = 1/50 s/GB', { mono: true, size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 158, '环边下 NIC 过交换机，慢 7.4 倍', { size: 9, color: 'var(--ink-faint)' }));

  // 两个目标形式
  body.push(sunkPanel(36, 192, 648, '式 (1) 网络总负载：Cost(π) = Σ V_e · β(π(i),π(j)) —— 最小化总字节代价', 10));
  body.push(sunkPanel(36, 226, 648, '式 (2) 环墙上时间：T_ring(π) = max V_e · β —— 由最慢边决定', 10));
  body.push(cap(36, 274, 'β_out > β_in（7.4×）：各边流量均匀时，两个形式都被「最小化跨域边数」驱动，理想是 0 条跨域边', { size: 9.5, color: 'var(--seal-deep)' }));

  // ring 数值
  body.push(cap(36, 300, 'ring all-reduce 各边流量均匀 V_e = 2(n−1)/n · M（取 training 4.1 式 (2)），各边并行：', { size: 9.5 }));
  body.push(cap(180, 323, '全域内', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="190" y="312" width="${4.72 * 8}" height="14" rx="3" fill="#a9bfa9"/>`);
  body.push(cap(190 + 4.72 * 8 + 8, 323, 'T = 1.75/370.8 ≈ 4.72 ms', { mono: true, size: 9 }));
  body.push(cap(180, 345, '4+4 拆分', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="190" y="334" width="${35 * 8}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(190 + 35 * 8 + 8, 345, 'T = 1.75/50 = 35 ms', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 366, body, { label: '放置目标函数：通信图边按拓扑取 β_in=1/370.8 或 β_out=1/50，式1求和总负载与式2取最慢边在各边流量均匀时都被最小化跨域边驱动；ring 全域内 4.72ms 对 4+4 拆分 35ms' }).svg();
}

/* ============================================================
 * 2.3 §5（afterHeading）— 放置环代价：域内 vs 4+4 拆分（7.4×）
 * ============================================================ */
function placementRingCost() {
  const UID = 'c2f';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f8ebe6', '#f1d8cf'], ['b', '#e9edf2', '#d9e1ea'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  const ring = (cx, cy, r) => Array.from({ length: 8 }, (_, k) => {
    const a = (-90 + 45 * k) * Math.PI / 180;
    return [+(cx + r * Math.cos(a)).toFixed(1), +(cy + r * Math.sin(a)).toFixed(1)];
  });

  body.push(cap(36, 26, '放置只换位置不多要卡：n=8 · M=1 GB ring——域内 4.72 ms vs 4+4 拆分 35 ms（7.4 倍）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 50, w: 268, h: 202, label: '域内放置（单 NVLink 域）' }));
  body.push(zone({ x: 404, y: 50, w: 280, h: 202, label: '4+4 拆分（节点 A + 节点 B）' }));

  // 左环：8 rank 全域内
  const L = ring(170, 156, 66);
  const lPath = 'M ' + L.map((p) => p.join(' ')).join(' L ') + ' Z';
  body.push(`<path class="dia-edge strong" d="${lPath}"/>`);
  body.push(easePulse(lPath, 0.2, 2.6));
  L.forEach(([x, y], k) => {
    body.push(`<circle cx="${x}" cy="${y}" r="13" fill="url(#${UID}-a)" stroke="#cf9d92" stroke-width="1.2"/>`);
    body.push(cap(x, y + 3, String(k), { mono: true, size: 8, anchor: 'middle' }));
  });

  // 右环：A0→A1→A2→A3→B3→B2→B1→B0→A0，两条跨域边
  const R = ring(544, 156, 66);
  const rLabels = ['A0', 'A1', 'A2', 'A3', 'B3', 'B2', 'B1', 'B0'];
  for (let k = 0; k < 8; k++) {
    const [x1, y1] = R[k], [x2, y2] = R[(k + 1) % 8];
    const cross = k === 3 || k === 7;
    body.push(`<line class="dia-edge${cross ? ' strong' : ''}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"${cross ? ' style="stroke:var(--seal)"' : ''}/>`);
    if (cross) body.push(easePulse(`M ${x1} ${y1} L ${x2} ${y2}`, k === 3 ? 0.8 : 1.2, 1.4));
  }
  R.forEach(([x, y], k) => {
    const isA = k < 4;
    body.push(`<circle cx="${x}" cy="${y}" r="13" fill="url(#${UID}-${isA ? 'a' : 'b'})" stroke="${isA ? '#cf9d92' : '#9fb0c6'}" stroke-width="1.2"/>`);
    body.push(cap(x, y + 3, rLabels[k], { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(622, 218, 'rail 3', { mono: true, size: 7.5 }));
  body.push(cap(472, 96, 'rail 0', { mono: true, size: 7.5, anchor: 'end' }));

  body.push(cap(354, 148, '7.4×', { size: 16, anchor: 'middle', color: 'var(--seal-deep)', weight: '700' }));
  body.push(cap(354, 168, '= 370.8/50', { mono: true, size: 9, anchor: 'middle' }));

  body.push(cap(170, 270, 'T = 1.75/370.8 ≈ 4.72 ms', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(170, 286, '跨域边 0 · 跨机字节 0', { size: 8.5, anchor: 'middle' }));
  body.push(cap(544, 270, 'T = 1.75/50 = 35 ms', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(544, 286, '跨域边 2 × 1.75 GB = 3.5 GB（两 rail 并行）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(360, 314, 'ring 每边流量 2(n−1)/n · M = 1.75 GB（取 training 4.1）；墙上时间由最慢边决定（式 2 取 max）', { size: 9, anchor: 'middle' }));

  body.push(gradCard(UID, 'ok', 36, 332, 316, 52, '#a9bfa9'));
  body.push(cap(194, 354, '命题 1：n ≤ C_dom 且某域空闲 ≥ n', { size: 10.5, anchor: 'middle', weight: '650' }));
  body.push(cap(194, 372, '域内放置零跨域（满 packing 前提）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'b', 368, 332, 316, 52, '#9fb0c6'));
  body.push(cap(526, 354, '命题 2：n > C_dom → 跨域边 ≥ k', { size: 10.5, anchor: 'middle', weight: '650' }));
  body.push(cap(526, 372, 'contiguous 达界：n=16、C_dom=8 → k_min=2、边 2', { size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 408, 'swap 局部最优：AABBAABB 跨域边 4、无改进单对 swap（AAAABBBB=2 全局最优）；ABABABAB=8、swap 0↔3 → 4', { mono: true, size: 9 }));
  body.push(sealCallout(36, 420, 648, '三反例收窄论断：满 packing 不可行 / 作业大于域 / 成对 swap 卡死——交换论证用「整块搬移」而非「成对 swap」', 9.5));

  return scene(720, 458, body, { label: '放置环代价：8 rank 单域环全走 NVSwitch 得 4.72 ms，4+4 拆分两条跨域边各 1.75 GB 走 NIC 得 35 ms，比值 7.4 倍；命题 1 满 packing 零跨域、命题 2 contiguous 达界、swap 局部最优反例' }).svg();
}

/* ============================================================
 * 2.3 §6（afterHeading）— 调度接线：gang 凑齐配额 ≠ 拓扑放得下
 * ============================================================ */
function topologyWiring() {
  const UID = 'c2n';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '放置约束卡在 admission/allocate：gang 保证配额凑齐，TAS 保证拓扑放得下，二者互补', { size: 12, color: 'var(--ink-soft)' }));

  // 两道校验
  body.push(gradCard(UID, 'ok', 36, 48, 316, 60, '#a9bfa9'));
  body.push(cap(52, 70, 'gang（2.1）：配额凑齐', { size: 11, weight: '650' }));
  body.push(cap(52, 90, 'minMember 满足才整组准入', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 48, 316, 60, '#aebcd2'));
  body.push(cap(384, 70, 'TAS：拓扑放得下', { size: 11, weight: '650' }));
  body.push(cap(384, 90, 'admission 前校验物理节点/拓扑域可容纳', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(360, 128, '都在 unsuspend 前校验', { size: 9, anchor: 'middle', color: 'var(--ink-soft)' }));

  // fragmentation 反例
  body.push(cap(36, 156, '碎片陷阱：一个 n=8 作业要求同域，集群有 8 张空闲卡但分散在 2 域——', { size: 10, color: 'var(--ink-soft)' }));
  [[36, '域 A：空闲 4'], [368, '域 B：空闲 4']].forEach(([x, t]) => {
    body.push(gradCard(UID, 'bad', x, 168, 316, 56, '#cf9d92', 8));
    body.push(cap(x + 16, 190, t, { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
    for (let i = 0; i < 4; i++) body.push(`<rect x="${x + 16 + i * 30}" y="200" width="24" height="14" rx="3" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.4"/>`);
    body.push(cap(x + 150, 212, '没有单域容得下 8', { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(sealCallout(36, 238, 648, 'gang 凑得齐配额却放不下拓扑 → 作业排队；8-GPU PodSet 跨两 4-GPU 节点会卡死在 kube-scheduler 层', 9.5));

  body.push(cap(36, 286, 'Kueue all-or-nothing 四层：配额 admission + TAS 放置 + waitForPodsReady + ProvisioningRequest；TAS 是拓扑层', { size: 9.5 }));
  body.push(cap(36, 304, 'Volcano：network-topology-aware plugin 在 allocate 里打分（tier 越低分越高），与 gang plugin 同会话；hard 不满足整组 Pending', { size: 9.5 }));
  body.push(cap(36, 322, '代价：TAS 增内存与调度延迟（官方 Drawbacks）；热替换 TASFailedNodeReplacement beta v0.14 接 3.4 故障编排', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 344, '权衡：拓扑感知用「更严可行域 + 可能排队」换「更低通信代价」；作业越通信密集（TP 逐层 all-reduce）越值得收紧', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 360, body, { label: '调度接线：gang 保证配额凑齐、TAS 保证拓扑放得下，都在 unsuspend 前校验；8 空闲卡分散 2 域时 gang 凑齐配额却放不下拓扑而排队，拓扑感知用排队换通信代价' }).svg();
}

/* ============================================================
 * 2.4 §2（afterHeading）— 主导份额定义：取各资源份额的 max
 * ============================================================ */
function dominantShareDef() {
  const UID = 'c2o';
  const body = [];
  body.push(gradDefs(UID, [['cpu', '#eef1f4', '#e2e7ec'], ['mem', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, '主导份额 = 用户各资源份额里最大的那个（式 1）；DRF 对主导份额做 max-min', { size: 12, color: 'var(--ink-soft)' }));

  // A/B 两资源份额条 → max
  const AX = 150, AW = 360; // 0..1
  [0, 1 / 3, 2 / 3, 1].forEach((v) => {
    const x = AX + v * AW;
    body.push(`<line class="dia-edge${v === 2 / 3 ? ' dash' : ''}" x1="${x}" y1="56" x2="${x}" y2="176"${v === 2 / 3 ? ' stroke="var(--seal)"' : ''}/>`);
    body.push(cap(x, 50, v === 0 ? '0' : v === 1 ? '1' : v === 1 / 3 ? '1/3' : '2/3', { mono: true, size: 8.5, anchor: 'middle' }));
  });
  const rows = [
    ['A CPU', 3 / 9, 'cpu', '3/9 = 1/3', false],
    ['A 内存', 12 / 18, 'seal', '12/18 = 2/3 ← 主导', true],
    ['B CPU', 6 / 9, 'seal', '6/9 = 2/3 ← 主导', true],
    ['B 内存', 2 / 18, 'cpu', '2/18 = 1/9', false],
  ];
  rows.forEach(([lab, v, g, val, dom], i) => {
    const y = 62 + i * 28;
    body.push(cap(140, y + 15, lab, { size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="${AX}" y="${y}" width="${(v * AW).toFixed(1)}" height="20" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(AX + v * AW + 8, y + 15, val, { mono: true, size: 9, color: dom ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(520, 196, 's_A = s_B = 2/3', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 216, 'A 看内存、B 看 CPU——DRF 拉平的是「最痛的那项」，不是每项资源；某资源需求为 0 则份额恒 0、不参与 max', { size: 9.5 }));

  // 两条候选路线反例
  body.push(cap(36, 244, '为什么不能平分总量 / 总资产（两条候选路线都失败）：', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'bad', 36, 256, 316, 64, '#cf9d92', 8));
  body.push(cap(52, 278, 'asset fairness（按价值折算平分）', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 296, 'B 只拿约 2.16 任务，可少于 1/n_user 总资源', { size: 8.5 }));
  body.push(cap(52, 310, '→ 违反 sharing incentive（还不如独占分区）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 256, 316, 64, '#cf9d92', 8));
  body.push(cap(384, 278, 'CEEI（竞争性均衡，Nash 积）', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 296, 'envy-free + Pareto，但不 strategy-proof', { size: 8.5 }));
  body.push(cap(384, 310, '→ 可虚报冷门资源需求抬高分配（B 仅 1.64 任务）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkPanel(36, 334, 648, 'DRF 放弃市场出清、改用主导份额 max-min，堵住谎报通道（§4 命题 5）', 10));

  return scene(720, 372, body, { label: '主导份额定义：A 内存份额 12/18 与 B CPU 份额 6/9 取 max 都得 2/3，DRF 拉平最痛的那项；asset fairness 违反 sharing incentive、CEEI 不 strategy-proof' }).svg();
}

/* ============================================================
 * 2.4 §3（block 0）— DRF 终态份额图：9 CPU/18 GB 例
 * ============================================================ */
function drfDominantShare() {
  const UID = 'c2g';
  const body = [];
  const nodes = [];
  body.push(gradDefs(UID, [['step', '#eef1f4', '#e2e7ec'], ['stepA', '#f8ebe6', '#f1d8cf'], ['soft', '#f4f0e3', '#ece4d0'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'DRF 终态份额（9 CPU + 18 GB，论文 Fig 3 重绘）：A 看内存、B 看 CPU——两条主导份额拉平到 2/3', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 46, 'progressive filling（并列取 B 先，复现 Table 1）：', { size: 9.5 }));
  const steps = [['① B', 'step'], ['② A', 'stepA'], ['③ A', 'stepA'], ['④ B', 'step'], ['⑤ A', 'stepA']];
  steps.forEach(([t, g], i) => {
    body.push(gradCard(UID, g, 36 + i * 78, 54, 70, 28, g === 'stepA' ? '#cf9d92' : '#aebcd2', 8));
    body.push(cap(36 + i * 78 + 35, 72, t, { mono: true, size: 10.5, anchor: 'middle' }));
  });
  body.push(cap(436, 72, '→ CPU 9/9 饱和，停', { size: 9.5 }));

  // 份额轴：x180..660 = 0..1
  const AX = 180, AW = 480;
  [0, 1 / 3, 2 / 3, 1].forEach((v) => {
    const x = AX + v * AW;
    body.push(`<line class="dia-edge${v === 2 / 3 ? ' dash' : ''}" x1="${x}" y1="112" x2="${x}" y2="268"${v === 2 / 3 ? ' stroke="var(--seal)"' : ''}/>`);
    body.push(cap(x, 106, v === 0 ? '0' : v === 1 ? '1' : v === 1 / 3 ? '1/3' : '2/3', { mono: true, size: 9, anchor: 'middle' }));
  });
  const rows = [
    ['A CPU', 6 / 18, 'soft', '3/9 = 6/18', false],
    ['A 内存', 12 / 18, 'seal', '12/18 = 2/3 ← A 主导', true],
    ['B CPU', 12 / 18, 'seal', '6/9 = 2/3 ← B 主导', true],
    ['B 内存', 2 / 18, 'soft', '2/18 = 1/9', false],
  ];
  rows.forEach(([lab, v, g, val, dom], i) => {
    const y = 120 + i * 38;
    body.push(cap(170, y + 15, lab, { size: 9.5, anchor: 'end' }));
    const w = v * AW;
    body.push(`<rect class="dia-bar dia-bar-${g === 'seal' ? 'seal' : 'soft'}${dom ? ' sig-bar' : ''}"${dom ? ` style="--i:${(0.4 + i * 0.4).toFixed(1)}"` : ''} x="${AX}" y="${y}" width="${w.toFixed(1)}" height="22" rx="3"${dom ? ` fill="url(#${UID}-seal)"` : ''}/>`);
    body.push(cap(AX + w + 8, y + 15, val, { mono: true, size: 9, color: dom ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(500, 282, '主导份额 s_A = s_B = 2/3', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  body.push(gradCard(UID, 'stepA', 36, 300, 316, 52, '#cf9d92'));
  body.push(cap(194, 322, 'A：3 任务 ⟨3 CPU, 12 GB⟩', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(194, 340, 's_A = max(3/9, 12/18) = 2/3（内存主导）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'step', 368, 300, 316, 52, '#aebcd2'));
  body.push(cap(526, 322, 'B：2 任务 ⟨6 CPU, 2 GB⟩', { mono: true, size: 11, anchor: 'middle', weight: '650' }));
  body.push(cap(526, 340, 's_B = max(6/9, 2/18) = 2/3（CPU 主导）', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 376, 'LP 交叉验证（式 2）：max(x,y) s.t. x+3y≤9、4x+y≤18、2x/9=y/3 → y=2x/3，CPU 先绑定 x=3、y=2（内存 14/18）', { mono: true, size: 9.5 }));
  body.push(cap(36, 394, '加权 DRF（按份额加权）：s̃_i = max_j(u_ij/w_ij)，u_ij=a_ij/c_j；w_A=1、w_B=2 → x=1.8、y=2.4，s_A 0.4 / s_B 0.8（比 = 权重比），s̃ 均衡 0.4', { size: 9 }));
  body.push(sealCallout(36, 404, 648, '误用分配量 a_ij/w_ij 得 x=1、y=8/3 与均衡矛盾——加权作用于份额；平台旋钮：Kueue fairSharing.weight / Volcano queue weight', 9.5));

  return scene(720, 442, body, { label: 'DRF 终态份额：progressive filling 五步 B A A B A，A 内存份额 12/18 与 B CPU 份额 6/9 两条主导份额拉平到 2/3，CPU 饱和内存 14/18；LP 交叉验证 x=3 y=2，加权 DRF 按份额加权' }).svg();
}

/* ============================================================
 * 2.4 §4（afterHeading）— DRF 五性质 + 三用户均衡反例
 * ============================================================ */
function drfFiveProperties() {
  const UID = 'c2h';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, 'DRF 五性质：一个「主导份额」标量同时回答分多少公平 / 谎报有没有用 / 会不会浪费', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['sharing incentive', 'Thm 10', '主导资源 ≥ 1/n_user', '共享不差于独占分区', 'ok'],
    ['主导份额均衡', 'Thm 13', 's_i = s_j', '需严格正需求', 'warm'],
    ['envy-free', 'Thm 11', '无人偏好', '别人的分配', 'cool'],
    ['Pareto efficient', 'Thm 9', '不降他人', '就无法再改进', 'cool'],
    ['strategy-proof', 'Thm 12', '谎报需求', '无益', 'ok'],
  ];
  cards.forEach(([name, thm, d1, d2, g], i) => {
    const x = 36 + i * 132, y = 50;
    body.push(gradCard(UID, g, x, y, 124, 88, g === 'ok' ? '#a9bfa9' : g === 'warm' ? '#cbb98d' : '#aebcd2'));
    body.push(cap(x + 12, y + 20, name, { size: 10, weight: '650', color: 'var(--ink)' }));
    body.push(cap(x + 12, y + 38, thm, { mono: true, size: 8.5 }));
    body.push(cap(x + 12, y + 58, d1, { size: 8 }));
    body.push(cap(x + 12, y + 72, d2, { size: 8 }));
  });
  body.push(cap(36, 160, '统一证明工具：continuous progressive filling——缩放 D_i/σ_i，所有活跃用户主导份额同速率 ε 增长，饱和即冻结（Appendix A.1）', { size: 9.5 }));

  // 三用户反例
  body.push(zone({ x: 36, y: 182, w: 648, h: 132, label: '均衡条件反例（三用户，9 CPU/18 GB——两用户不足以暴露）' }));
  const demands = [['A ⟨1 CPU, 4 GB⟩', 52, 'cool'], ['B ⟨3 CPU, 0 GB⟩', 214, 'warm'], ['C ⟨0 CPU, 1 GB⟩', 376, 'ok']];
  demands.forEach(([t, x, g]) => {
    body.push(gradCard(UID, g, x, 212, 150, 36, g === 'warm' ? '#cbb98d' : g === 'ok' ? '#a9bfa9' : '#aebcd2', 8));
    body.push(cap(x + 75, 234, t, { mono: true, size: 10, anchor: 'middle' }));
  });
  // 终态主导份额 mini bars（1/2 vs 3/4 vs 1/2）
  body.push(`<line class="dia-edge dash" x1="552" y1="232" x2="664" y2="232"/>`);
  body.push(cap(668, 228, '1/2', { mono: true, size: 7.5, anchor: 'end' }));
  [['A', 560, 30, 'soft'], ['B', 596, 45, 'seal'], ['C', 632, 30, 'soft']].forEach(([lab, x, h, g]) => {
    body.push(`<rect class="dia-bar dia-bar-${g}${g === 'seal' ? ' sig-bar' : ''}"${g === 'seal' ? ' style="--i:0.6"' : ''} x="${x}" y="${262 - h}" width="24" height="${h}" rx="3"${g === 'seal' ? ` fill="url(#${UID}-seal)"` : ''}/>`);
    body.push(cap(x + 12, 276, `${lab} ${h === 45 ? '3/4' : '1/2'}`, { mono: true, size: 7.5, anchor: 'middle', color: h === 45 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 270, '内存先饱和：份额同涨到 1/2 时内存 18/18 用尽（A 9 + C 9），CPU 仅 27/4', { mono: true, size: 9 }));
  body.push(cap(52, 288, 'B 零内存需求 → 不受饱和约束，续占剩余 9/4 CPU：s_B = (27/4)/9 = 3/4 > s_A = s_C = 1/2', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 306, '两用户 A⟨1,4⟩/B⟨3,0⟩ 时 CPU 先饱和、均衡仍成立——须零 CPU 需求的 C 先耗尽内存才暴露续涨', { size: 8 }));

  body.push(cap(36, 336, '四必需性质 ↔ 平台故障模式：sharing incentive = 性能隔离下界（否则租户要求物理分池）· strategy-proof = 堵需求谎报', { size: 9.5 }));
  body.push(cap(36, 354, 'envy-free = 横向公平感 · Pareto = 不浪费；Table 2：asset fairness 缺 sharing incentive、CEEI 缺 strategy-proof，唯 DRF 满足四必需性质', { size: 9.5 }));
  body.push(sealCallout(36, 364, 648, 'resource monotonicity 不在五性质（Thm 6 不可能性）：内存 18→36 GB 使 B 2→1.5 任务——扩容不承诺人人受益', 9.5));
  body.push(cap(36, 404, 'population monotonicity（Thm 14）严格正需求下成立：租户退租不损害在租租户——与 resource monotonicity 方向相反勿混', { size: 9.5 }));

  return scene(720, 420, body, { label: 'DRF 五性质卡片：sharing incentive、主导份额均衡、envy-free、Pareto、strategy-proof 及论文定理编号；三用户反例中内存先饱和，零内存需求的 B 续涨到 3/4 破坏均衡，两用户不足以暴露' }).svg();
}

/* ============================================================
 * 2.4 §5（afterHeading）— 离散 GPU 桥 + resource monotonicity 反例
 * ============================================================ */
function discreteBridgeMonotonic() {
  const UID = 'c2p';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['warm', '#f7edde', '#f0e1c8'], ['bad', '#f8ebe6', '#f1d8cf'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 26, '离散整数 GPU 的公平损失有界（≤1 个 max-task）；但 DRF 不满足 resource monotonicity', { size: 12, color: 'var(--ink-soft)' }));

  // 离散桥：8 GPU + 12 GB
  body.push(cap(36, 52, '离散桥（命题 6 / Thm 7）：8 GPU + 12 GB，A⟨1 GPU,4 GB⟩、B⟨1 GPU,1 GB⟩，max-task GPU 分量 = 1', { size: 9.5, color: 'var(--ink-soft)' }));
  const AX = 150, AW = 300; // 0..6 任务
  [['连续理想 A', 1.8, 'warm', '1.8'], ['离散 A', 2, 'ok', '2'], ['连续理想 B', 4.8, 'warm', '4.8'], ['离散 B', 4, 'ok', '4']].forEach(([lab, v, g, val], i) => {
    const y = 64 + i * 26;
    body.push(cap(140, y + 14, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(1)}" x="${AX}" y="${y}" width="${v * 50}" height="18" rx="3" fill="url(#${UID}-${g})" stroke="${g === 'ok' ? '#a9bfa9' : '#cbb98d'}" stroke-width="0.8"/>`);
    body.push(cap(AX + v * 50 + 8, y + 14, `${val} 任务`, { mono: true, size: 9 }));
  });
  body.push(cap(480, 90, 'GPU 偏差：', { size: 9.5 }));
  body.push(cap(480, 110, 'A |2−1.8| = 0.2', { mono: true, size: 9.5 }));
  body.push(cap(480, 130, 'B |4−4.8| = 0.8', { mono: true, size: 9.5 }));
  body.push(cap(480, 150, '都 ≤ 1 个 max-task', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 184, '逐机器 progressive filling：余量 ≥ max-task 就分，不足即换机；偏差被最后一台机器余量界住（< max-task）', { size: 9, color: 'var(--ink-faint)' }));

  // resource monotonicity 反例
  body.push(cap(36, 214, 'resource monotonicity 反例（命题 7 / Thm 6）：内存翻倍，B 反而少拿', { size: 10, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'warm', 36, 226, 316, 64, '#cbb98d', 8));
  body.push(cap(52, 248, '9 CPU + 18 GB', { size: 10.5, weight: '650' }));
  body.push(cap(52, 268, 'DRF：A 3 任务、B 2 任务', { size: 9 }));
  body.push(cap(52, 282, '均衡 2x/9=y/3，CPU 绑定', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 226, 316, 64, '#cf9d92', 8));
  body.push(cap(384, 248, '9 CPU + 36 GB（内存翻倍）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(384, 268, 'DRF：A 4.5 任务、B 1.5 任务', { size: 9 }));
  body.push(cap(384, 282, 'B 从 2 降到 1.5——内存多了反而少拿', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(edge([352, 258], [368, 258], { pulse: true, dur: 1.3, delay: 0.5, uid: UID, eid: 'm' }));
  body.push(arrowHead(368, 258, 1, 0));

  body.push(sealCallout(36, 304, 648, '扩容别用 resource monotonicity 做承诺：sharing incentive + Pareto 必然放弃它（Thm 6）；DRF 主动放弃', 9.5));
  body.push(cap(36, 344, 'population monotonicity（Thm 14）方向相反、严格正需求下成立：租户退租释放资源，在租租户份额只涨不缩', { size: 9.5 }));
  body.push(cap(36, 362, 'Thm 6：sharing incentive + Pareto 前提下保不住资源单调——「人少了资源相对多」与「资源多了人不变」是两条不同性质', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 378, body, { label: '离散 GPU 桥：8GPU/12GB 离散 A2 B4 对连续理想 1.8/4.8，偏差 0.2/0.8 都≤1 max-task；resource monotonicity 反例内存 18→36 使 B 2→1.5，扩容不承诺人人受益' }).svg();
}

/* ============================================================
 * 2.4 §6（afterHeading）— DRF 到平台：公平插件 + 配额硬墙 + 隔离三层
 * ============================================================ */
function drfPlatform() {
  const UID = 'c2q';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 26, '理论落到平台三层：调度器公平插件、配额隔离对象、租户边界——公平 ≠ 隔离', { size: 12, color: 'var(--ink-soft)' }));

  // 公平插件：瞬时 vs 历史
  body.push(gradCard(UID, 'warm', 36, 48, 316, 64, '#cbb98d', 8));
  body.push(cap(52, 70, 'Volcano drf：瞬时主导份额', { size: 10.5, weight: '650' }));
  body.push(cap(52, 88, 'allocate 会话里选最穷（主导份额小）者优先', { size: 8.5 }));
  body.push(cap(52, 102, '= §3 Algorithm 1 的在线化', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'cool', 368, 48, 316, 64, '#aebcd2', 8));
  body.push(cap(384, 70, 'Volcano fairshare / Kueue Admission FS', { size: 10, weight: '650' }));
  body.push(cap(384, 88, 'fairshare：namespace resource-seconds 半衰期 240 min，不抢占', { size: 8.5 }));
  body.push(cap(384, 102, 'Admission FS：LocalQueue 历史用量（beta v0.15）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 132, 'Kueue Fair Sharing DRS（stable v0.7）：fairSharing.weight 加权、weightedShare 记录，抢占按 DRS 排序', { size: 9.5 }));
  body.push(sunkPanel(36, 142, 648, '无抢占环：A 抢 B ⟹ DRS_A < DRS_B；B 抢 A ⟹ DRS_B < DRS_A，矛盾 → 不会互相抢占', 9.5));

  // 配额硬墙 vs DRF 软公平
  body.push(cap(36, 188, '配额层级教学链：', { size: 10, color: 'var(--ink-soft)' }));
  const chain = [['namespace ResourceQuota', '租户硬墙（超额拒绝创建）', 'bad'], ['ClusterQueue', '队列配额 + cohort 借用（2.2）', 'warm'], ['DRF / DRS', '队列间软公平（墙内怎么分）', 'ok']];
  chain.forEach(([t, s, g], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 200, 204, 56, g === 'bad' ? '#cf9d92' : g === 'warm' ? '#cbb98d' : '#a9bfa9', 8));
    body.push(cap(x + 14, 222, t, { size: 9.5, weight: '650' }));
    body.push(cap(x + 14, 240, s, { size: 8 }));
  });
  body.push(cap(36, 278, 'ResourceQuota 是硬墙、DRF 是软公平，两者正交：先划租户边界，再在边界内/队列间做 DRF', { size: 9, color: 'var(--ink-faint)' }));

  // 隔离三层
  body.push(cap(36, 306, 'DRF 公平分配 ≠ 租户隔离：公平解决「分多少」，隔离解决「看不见、干扰不到、逃不出」', { size: 9.5, color: 'var(--seal-deep)' }));
  const iso = [['NetworkPolicy', '互相看不见（网络微分段）'], ['节点亲和 + taint', '干扰不到（专属节点池）'], ['gVisor/Kata 沙箱', '逃不出（运行时隔离）']];
  iso.forEach(([t, s], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'cool', x, 318, 204, 50, '#aebcd2', 8));
    body.push(cap(x + 14, 338, t, { size: 9.5, weight: '650' }));
    body.push(cap(x + 14, 356, s, { size: 8, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 388, '三层 DRF 都不覆盖（机制归 9.1 / 9.2）；混部干扰隔离 QoS/LLC/MBW 归 7.2', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 404, body, { label: 'DRF 到平台三层：Volcano drf 瞬时公平 + fairshare 历史衰减、Kueue DRS 无抢占环；配额硬墙 ResourceQuota→ClusterQueue→DRF 软公平；隔离三层 NetworkPolicy/节点亲和/沙箱，公平≠隔离' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/01-gang-scheduling-volcano',
    replacesBlock: 0,
    title: 'gang 死锁见证：2 张卡两作业各持 1 互等（Σ(需求−1) ≥ 池容量）',
    svg: gangDeadlockWitness,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/01-gang-scheduling-volcano',
    afterHeading: /^## 3\. /,
    title: 'K8S 原生 gang：三层链 + 两步机制 + 三边界（beta 默认关）',
    svg: nativeGangChain,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/01-gang-scheduling-volcano',
    replacesBlock: 1,
    title: 'Volcano 会话循环：actions 五阶段 × 26 注册 plugins（无 share）',
    svg: volcanoSessionLoop,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/02-queues-quota-preemption',
    afterHeading: /^## 1\. /,
    title: '配额两道 gate：ResourceQuota 管创建、ClusterQueue 管准入',
    svg: quotaHierarchy,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/02-queues-quota-preemption',
    afterHeading: /^## 2\. /,
    title: 'Volcano 三级份额：guarantee ≤ deserved ≤ capability（proportion/capacity 互斥）',
    svg: volcanoQueueTiers,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/02-queues-quota-preemption',
    replacesBlock: 0,
    title: 'Kueue cohort 借用两阶段：ℓ_A=2 使 B 最多 10、A 免 reclaim',
    svg: cohortBorrowTwoPhase,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/02-queues-quota-preemption',
    afterHeading: /^## 4\. /,
    title: '整组抢占 vs 逐 Pod 搁浅：k=8 搁浅 87.5% = 420 GPU·s',
    svg: gangPreemptionStranding,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/03-topology-aware-scheduling',
    replacesBlock: 0,
    title: 'fabric/rail 输入：域内 370.8 vs 跨机 50 GB/s = 7.4×（按有效带宽）',
    svg: fabricRailRecap,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/03-topology-aware-scheduling',
    afterHeading: /^## 3\. /,
    title: '拓扑对象：Kueue levels 层级 vs Volcano HyperNode tier 树',
    svg: topologyObjects,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/03-topology-aware-scheduling',
    afterHeading: /^## 4\. /,
    title: '放置目标函数：边按拓扑取 β，求和与取最慢边都驱动最小化跨域边',
    svg: placementObjective,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/03-topology-aware-scheduling',
    afterHeading: /^## 5\. /,
    title: '放置环代价：域内 4.72 ms vs 4+4 拆分 35 ms（C_dom 与 swap 反例）',
    svg: placementRingCost,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/03-topology-aware-scheduling',
    afterHeading: /^## 6\. /,
    title: '调度接线：gang 凑齐配额 ≠ 拓扑放得下（碎片陷阱）',
    svg: topologyWiring,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    afterHeading: /^## 2\. /,
    title: '主导份额定义：取各资源份额的 max（asset fairness/CEEI 反例）',
    svg: dominantShareDef,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    replacesBlock: 0,
    title: 'DRF 主导份额：9 CPU/18 GB 例 s_A = s_B = 2/3（含加权 DRF 对照）',
    svg: drfDominantShare,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    afterHeading: /^## 4\. /,
    title: 'DRF 五性质 + 三用户均衡反例（s_B 3/4 > s_A = s_C 1/2）',
    svg: drfFiveProperties,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    afterHeading: /^## 5\. /,
    title: '离散 GPU 桥（偏差 ≤1 max-task）+ resource monotonicity 反例',
    svg: discreteBridgeMonotonic,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    afterHeading: /^## 6\. /,
    title: 'DRF 到平台三层：公平插件 + 配额硬墙 + 隔离（公平 ≠ 隔离）',
    svg: drfPlatform,
  },
];
