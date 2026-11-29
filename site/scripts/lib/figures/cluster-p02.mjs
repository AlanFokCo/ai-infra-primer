// cluster P2（02-batch-scheduling）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 gpu-p01.mjs / cluster-p01.mjs。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W1 P2 review fix round 1 闭环后产图）：caption 与章正文同步——
// Volcano 26 注册 plugins（+util 27 子目录，无 share plugin）/ Queue·PodGroup v1beta1 /
// DRF 三用户反例（两用户不足以暴露）/ 加权 share 口径（s̃ = max(u_ij/w_ij)，非分配量）/
// C_dom 域容量符号 / 死锁充要 Σ(k_i−1) ≥ C_cap（旧 C_cap=3 两作业构造已纠正）。
// census：2.1 block0 死锁见证 / block1 Volcano 会话循环；2.2 block0 cohort 两阶段；
//         2.3 block0 fabric/rail recap；2.4 block0 终态份额图。
// 签名插入：2.2 §4 整组抢占搁浅账 / 2.3 §5 放置环代价 / 2.4 §4 五性质+三用户反例。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 gpu 先例）。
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
 * 2.1 §2（block 0）— gang 死锁见证：C_cap=2 两作业 + gang 对照
 * ============================================================ */
function gangDeadlockWitness() {
  const UID = 'c2a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'gang 死锁见证：C_cap = 2、两作业各需 2 —— Σ(k_i−1) = 2 ≥ C_cap，各持 1 卡互等（命题 1）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 300, h: 150, label: 'GPU 池 C_cap = 2（f = 0）' }));
  const g0 = node({ id: 'g0', x: 52, y: 80, w: 128, h: 48, role: 'attn', title: 'GPU0 · job-A', sub: 'rank0 Running，等 rank1', titleSize: 10, subSize: 7.5 });
  const g1 = node({ id: 'g1', x: 196, y: 80, w: 128, h: 48, role: 'attn', title: 'GPU1 · job-B', sub: 'rank0 Running，等 rank1', titleSize: 10, subSize: 7.5 });
  nodes.push(g0, g1); body.push(g0.svg, g1.svg);
  body.push(cap(116, 146, 'a_A = 1，缺 1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(260, 146, 'a_B = 1，缺 1', { mono: true, size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge dash" d="M 116 168 H 260"/>`);
  body.push(arrowHead(116, 168, -1, 0));
  body.push(arrowHead(260, 168, 1, 0));
  body.push(cap(188, 184, '互等：无空卡，(A2) 不释放', { size: 8, anchor: 'middle' }));

  body.push(zone({ x: 368, y: 48, w: 316, h: 150, label: '死锁充要条件（A1–A3）' }));
  body.push(cap(384, 84, 'Σ a_i + f = C_cap（守恒，式 1）', { mono: true, size: 9.5 }));
  body.push(cap(384, 106, '死锁可达 ⟺ Σ(k_i−1) ≥ C_cap（式 2）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(384, 128, '见证：1+1 = 2 ≥ 2 ✓ 各持 1 卡', { size: 9 }));
  body.push(cap(384, 150, '反例：C_cap=3、两作业各需 2 → Σ=2 < 3', { size: 9 }));
  body.push(cap(384, 166, '空卡必被分走（A1）→ 无死锁（旧构造纠正）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 186, 'f=0 · 有效 u_GPU = 0 · 等待无上界', { mono: true, size: 9 }));

  const inv = node({ id: 'inv', x: 36, y: 224, w: 300, h: 52, role: 'norm', title: 'gang 不变式：a_i ∈ {0, k_i}', sub: '部分分配永不持有资源（式 3）', mono: true, titleSize: 12, subSize: 8.5 });
  const p2 = node({ id: 'p2', x: 368, y: 224, w: 316, h: 52, role: 'attn', title: '命题 2：死锁消除', sub: '占卡作业必完整 → 终将释放（反证）', titleSize: 12, subSize: 8.5 });
  nodes.push(inv, p2); body.push(inv.svg, p2.svg);
  body.push(edge(inv, p2, { nodes, pulse: true, strong: true, dur: 1.4, delay: 0.8, uid: UID, eid: 'g' }));
  body.push(arrowHead(p2.left[0], p2.left[1], 1, 0));

  body.push(cap(36, 296, 'gang 串行化账：C_cap=2 · t_job=5 → 完成时刻 5 与 10，makespan 10，运行期间 u_GPU = 1', { size: 9.5 }));
  body.push(cap(140, 326, '时间', { size: 9, anchor: 'end' }));
  body.push(timeline({
    x: 150, y: 322, w: 480,
    ticks: [{ x: 150, label: '0' }, { x: 390, label: '5' }, { x: 630, label: '10' }],
    spans: [{ x1: 150, x2: 390, tone: 'ink', label: 'job-A（2 卡）' }, { x1: 390, x2: 630, tone: 'seal', label: 'job-B（2 卡）' }],
  }));

  body.push(cap(36, 364, '碎片空闲（式 4）：f_idle = C_cap − k⌊C_cap/k⌋ —— C_cap=20、k=16 → 4 卡（20%）；C_cap=3、k=2 → 1 卡（33.3%）', { mono: true, size: 9.5 }));
  body.push(cap(36, 382, '免死锁 ≠ 免饥饿（命题 3）：C_cap=4 大作业 k=4 对 k=1 小作业流可永不准入 —— aging/优先级/预留归 2.2', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 398, body, { label: 'gang 死锁见证：两张卡被两作业各持一个 rank 互等，死锁可达当且仅当 Σ(k_i−1)≥C_cap；gang 不变式 a_i∈{0,k_i} 消除死锁，串行化 makespan 10，代价是碎片空闲与排队' }).svg();
}

/* ============================================================
 * 2.1 §4（block 1）— Volcano 会话循环：actions 五阶段 × plugins 26
 * ============================================================ */
function volcanoSessionLoop() {
  const UID = 'c2b';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Volcano v1.16.1 会话式调度：actions 是调度阶段、plugins 是算法细节 —— 两层别混', { size: 12, color: 'var(--ink-soft)' }));

  const vc = node({ id: 'vc', x: 36, y: 48, w: 120, h: 40, role: 'plain', title: 'vcctl', mono: true, titleSize: 12 });
  const ad = node({ id: 'ad', x: 196, y: 48, w: 160, h: 40, role: 'op', title: 'admission', sub: 'webhook 校验', titleSize: 11, subSize: 8 });
  const cm = node({ id: 'cm', x: 396, y: 48, w: 288, h: 40, role: 'proj', title: 'controllermanager', sub: 'Queue / PodGroup / VCJob CM', titleSize: 11, subSize: 8 });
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
    ['a0', 'enqueue', 'pending→inqueue', 'op'],
    ['a1', 'allocate', '预测+优化选节点 bind', 'proj'],
    ['a2', 'preempt', '同队列内高优抢低优', 'attn'],
    ['a3', 'reclaim', '跨队列回收超 deserved', 'attn'],
    ['a4', 'backfill', '回填 pending 任务', 'norm'],
  ].map(([id, title, sub, role], i) => {
    const n = node({ id, x: 52 + i * 122, y: 204, w: 112, h: 44, role, title, sub, mono: true, titleSize: 10.5, subSize: 7 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  body.push(edge(op, acts[0], { nodes, portFrom: op.bottom, portTo: acts[0].top, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'o' }));
  body.push(arrowHead(acts[0].top[0], acts[0].top[1], 0, 1));
  for (let i = 0; i < 4; i++) {
    const dash = i === 1 || i === 2; // preempt/reclaim 需显式加入默认配置
    body.push(edge(acts[i], acts[i + 1], { nodes, dash, pulse: true, dur: 1.0, delay: 0.8 + i * 0.2, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(acts[i + 1].left[0], acts[i + 1].left[1], 1, 0));
  }

  const pl = node({ id: 'pl', x: 52, y: 268, w: 600, h: 40, role: 'data', title: 'plugins 提供算法细节（tiers 分层）：gang / drf / priority / predicates / nodeorder / proportion / binpack …', sub: '26 个注册 plugin（factory.go L25-50）+ util 辅助 = 27 子目录 · 没有 share plugin', titleSize: 9.5, subSize: 8.5 });
  nodes.push(pl); body.push(pl.svg);
  body.push(edge(acts[1], pl, { nodes, portFrom: acts[1].bottom, portTo: [230, 268], dash: true, arrow: false, uid: UID, eid: 'p' }));
  body.push(cap(660, 262, 'gang plugin 查 minMember（不变式 3 实现侧）', { size: 8, anchor: 'end' }));
  body.push(cap(52, 322, '默认 actions："enqueue, allocate, backfill" —— preempt/reclaim 需显式加入才生效', { size: 8.5 }));
  body.push(cap(652, 322, 'close session → 下一会话', { mono: true, size: 8.5, anchor: 'end' }));

  body.push(cap(36, 356, 'PodGroup（scheduling.volcano.sh/v1beta1）：minMember=16 · minResources 16 GPU · subGroupPolicy 二级 gang（自 v1.14）', { mono: true, size: 9.5 }));
  body.push(cap(36, 374, 'gang plugin ready 计数：Binding/Bound/Running/Allocated/Succeed/Pipelined；不足则 evict/回收', { size: 9.5 }));
  body.push(cap(36, 392, 'enqueue gate 拦截 → 无 pending Pod → reclaim/preempt 无 Pod 可操作：排查「抢不到资源」先看 enqueue 再看配置', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 410, '集成硬分界：Volcano 替换调度循环 · Koordinator 走 framework 插件（7.1）· Kueue 走 admission gate（2.2）· 原生 gang beta 默认关', { size: 9.5 }));

  return scene(720, 426, body, { label: 'Volcano 架构与会话循环：vcctl 经 admission 到 controllermanager，scheduler 每会话 open snapshot 后按序执行 enqueue allocate preempt reclaim backfill 五个 actions，26 个注册 plugins 提供算法细节，close session' }).svg();
}

/* ============================================================
 * 2.2 §3（block 0）— Kueue cohort 借用两阶段：两端上限 + 守恒
 * ============================================================ */
function cohortBorrowTwoPhase() {
  const UID = 'c2c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'Kueue cohort 借用两阶段：lendingLimit 卡借出端、borrowingLimit 卡借入端 —— 借用零和（Σa ≤ Σq_quota = 16）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 48, w: 648, h: 180, label: 'cohort team-ab（16 GPU = nominal 8 + 8）· API kueue.x-k8s.io/v1beta2' }));
  const ta = node({ id: 'ta', x: 52, y: 84, w: 280, h: 64, role: 'proj', title: 'team-a-cq · nominal 8', sub: 'lendingLimit ℓ_A = 2（最多借出 2，留 6 给自己）', titleSize: 12, subSize: 8.5 });
  const tb = node({ id: 'tb', x: 388, y: 84, w: 280, h: 64, role: 'attn', title: 'team-b-cq · nominal 8', sub: 'borrowingLimit b_B = 4（最多借入 4）', titleSize: 12, subSize: 8.5 });
  nodes.push(ta, tb); body.push(ta.svg, tb.svg);
  body.push(edge(ta, tb, { nodes, pulse: true, strong: true, dur: 1.4, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(tb.left[0], tb.left[1], 1, 0));
  body.push(cap(360, 108, '借 2', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 172, 'phase1：a_A = 0（A 闲）', { mono: true, size: 9 }));
  body.push(cap(52, 190, 'B 可借 = min(b_B, min(ℓ_A, 8−a_A)) = min(4, 2) = 2', { mono: true, size: 9 }));
  body.push(cap(52, 208, 'a_B = 8 + 2 = 10（不是 12 —— ℓ_A 替 A 保留 6 卡）', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));

  const ph2 = node({ id: 'ph2', x: 36, y: 252, w: 300, h: 56, role: 'norm', title: 'phase2：A 提交 6 卡作业', sub: '自有可用 8 − 2 = 6 → a_A = 6', titleSize: 11.5, subSize: 9 });
  const cons = node({ id: 'cons', x: 368, y: 252, w: 316, h: 56, role: 'attn', title: 'Σa = 6 + 10 = 16 = Σq_quota 饱和', sub: 'A 直接准入 · 无需 reclaim（式 2 硬约束）', mono: true, titleSize: 12, subSize: 8.5 });
  nodes.push(ph2, cons); body.push(ph2.svg, cons.svg);
  body.push(edge(ph2, cons, { nodes, pulse: true, dur: 1.3, delay: 1.0, uid: UID, eid: 'c' }));
  body.push(arrowHead(cons.left[0], cons.left[1], 1, 0));

  body.push(cap(36, 332, '对照：ℓ_A 未设 → B 借 min(4, 8) = 4、准入 12；A 的 6 卡作业使 12 + 6 = 18 > 16，被守恒式 (2) 挡住', { size: 9.5 }));
  const r1 = node({ id: 'r1', x: 36, y: 352, w: 220, h: 40, role: 'op', title: 'A 须 reclaim 2 卡', sub: 'reclaimWithinCohort', titleSize: 10.5, subSize: 8 });
  const r2 = node({ id: 'r2', x: 296, y: 352, w: 180, h: 40, role: 'data', title: 'B：12 → 10', mono: true, titleSize: 12 });
  const r3 = node({ id: 'r3', x: 516, y: 352, w: 168, h: 40, role: 'norm', title: 'A 准入 6 · Σa = 16', titleSize: 10.5 });
  nodes.push(r1, r2, r3); body.push(r1.svg, r2.svg, r3.svg);
  body.push(edge(r1, r2, { nodes, pulse: true, dur: 1.2, delay: 1.4, uid: UID, eid: 'r1' }));
  body.push(arrowHead(r2.left[0], r2.left[1], 1, 0));
  body.push(edge(r2, r3, { nodes, pulse: true, dur: 1.2, delay: 1.8, uid: UID, eid: 'r2' }));
  body.push(arrowHead(r3.left[0], r3.left[1], 1, 0));

  body.push(cap(36, 414, '官方 CPU 例：team-a 9 / team-b 12 同 cohort，ℓ_B=1 → a 最多 9+1=10；b_A=1 → 同 10；均未设 → 21（机制锚，不与 GPU 章脊混算）', { size: 9.5 }));
  body.push(cap(36, 432, 'lendingLimit 是准入时上限非状态不变式；借出方 nominal 靠准入排序 + reclaim 保障；ℓ=0 禁借用（推论）', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 448, body, { label: 'cohort 借用两阶段：A lendingLimit 2 使 B 最多准入 10 而非 12，阶段二 A 自有 6 卡直接准入 Σa=16 守恒饱和；若未设 lendingLimit B 准入 12，A 须 reclaim 2 卡才能准入' }).svg();
}

/* ============================================================
 * 2.2 §4（afterHeading）— 整组抢占 vs 逐 Pod 搁浅账
 * ============================================================ */
function gangPreemptionStranding() {
  const UID = 'c2d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '抢占粒度是硬指标：逐 Pod 抢 gang 作业搁浅 (k−1)/k —— 整组抢占维持 a_i ∈ {0, k_i}（命题 2）', { size: 12, color: 'var(--ink-soft)' }));

  // 左：逐 Pod 抢占 k=8 驱逐 1
  body.push(zone({ x: 36, y: 48, w: 316, h: 170, label: '逐 Pod 抢占（原生 kube-scheduler）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 52 + c * 70, y = 80 + r * 36;
    const role = k === 0 ? 'attn' : 'data';
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="${y}" width="64" height="30" rx="6"/></g>`);
    body.push(cap(x + 32, y + 19, k === 0 ? 'rank0 驱逐' : `rank${k}`, { mono: true, size: 7.5, anchor: 'middle', color: k === 0 ? 'var(--seal-deep)' : undefined }));
  }
  body.push(cap(52, 166, '剩 7 卡被占但作业不完整 → 跑不动', { size: 8.5 }));
  body.push(cap(52, 184, '搁浅 7/8 = 87.5% · k=2 搁浅 50%', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 202, 't_recreate=60s → 7×60 = 420 GPU·s 白等', { mono: true, size: 8.5 }));

  // 右：整组抢占
  body.push(zone({ x: 368, y: 48, w: 316, h: 170, label: '整组抢占（Kueue Workload 粒度）' }));
  for (let k = 0; k < 8; k++) {
    const r = k < 4 ? 0 : 1, c = k % 4;
    const x = 384 + c * 70, y = 80 + r * 36;
    body.push(`<g class="dia-node dia-node-norm"><rect x="${x}" y="${y}" width="64" height="30" rx="6"/></g>`);
    body.push(cap(x + 32, y + 19, `rank${k}`, { mono: true, size: 8, anchor: 'middle' }));
  }
  body.push(cap(384, 166, '整组驱逐 → a_i：k → 0 · k 卡一次性释放', { size: 8.5 }));
  body.push(cap(384, 184, '天然 gang 一致（命题 2）', { size: 9, weight: '650' }));
  body.push(cap(384, 202, 'Volcano：gang plugin 回滚跌破 minMember 组', { size: 8 }));

  // 章脊释放账
  body.push(cap(36, 248, '章脊释放账：B（p_prio 1000）需 8 卡，A（p_prio 100）持 12（nominal 8 + 借 4），cohort 空闲 16 − 12 = 4', { size: 9.5 }));
  const q1 = node({ id: 'q1', x: 36, y: 272, w: 200, h: 44, role: 'attn', title: 'reclaimWithinCohort=Any', sub: '从超 nominal 的 A 回收 4 卡', titleSize: 9.5, subSize: 8 });
  const q2 = node({ id: 'q2', x: 276, y: 272, w: 160, h: 44, role: 'data', title: 'A：12 → 8', mono: true, titleSize: 12 });
  const q3 = node({ id: 'q3', x: 476, y: 272, w: 208, h: 44, role: 'norm', title: 'B 准入 8 · Σa = 16 守恒', sub: '整组释放 4 卡 · 无搁浅', titleSize: 10.5, subSize: 8 });
  nodes.push(q1, q2, q3); body.push(q1.svg, q2.svg, q3.svg);
  body.push(edge(q1, q2, { nodes, pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: '1' }));
  body.push(arrowHead(q2.left[0], q2.left[1], 1, 0));
  body.push(edge(q2, q3, { nodes, pulse: true, dur: 1.2, delay: 1.0, uid: UID, eid: '2' }));
  body.push(arrowHead(q3.left[0], q3.left[1], 1, 0));

  body.push(cap(36, 344, '三平台粒度：Kueue Workload（整个准入单位）· Volcano task 驱逐 + gang 回滚（净效果整组）· 原生逐 Pod 须 workload-aware', { size: 9.5 }));
  body.push(cap(36, 362, '抢占是吞吐/公平工具非延迟工具：grace 30s + 重排队 + 重启分钟级 —— 在线 serving 靠 PDB + 优先级保护避免被抢', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 380, 'grace 窗口勿混：terminationGracePeriodSeconds 30s（平台驱逐缓冲）vs DeepInfer 1 min（serving 迁移缓冲，recap inference 8.5）', { size: 9.5 }));

  return scene(720, 396, body, { label: '抢占粒度对比：逐 Pod 从 k=8 gang 作业驱逐 1 个 Pod 搁浅 7/8 即 87.5%、420 GPU·s；整组抢占一次性释放 k 卡无搁浅；章脊 reclaim 4 卡使 B 准入 8、Σa=16 守恒' }).svg();
}

/* ============================================================
 * 2.3 §2（block 0）— fabric/rail recap：域内 NVLink vs 跨机 NIC
 * ============================================================ */
function fabricRailRecap() {
  const UID = 'c2e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '放置的输入 recap：域内 NVLink 有效 370.8 GB/s vs 跨机 NIC 50 GB/s —— 有效口径 7.4×（raw 9×）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 52, w: 280, h: 170, label: '节点 A（NVLink 域，8 GPU 全互连）' }));
  body.push(zone({ x: 404, y: 52, w: 280, h: 170, label: '节点 B（NVLink 域）' }));
  for (let k = 0; k < 4; k++) {
    const y = 82 + k * 30;
    body.push(`<g class="dia-node dia-node-attn"><rect x="52" y="${y}" width="140" height="24" rx="6"/></g>`);
    body.push(cap(122, y + 16, `GPU${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<g class="dia-node dia-node-cache"><rect x="202" y="${y}" width="80" height="24" rx="6"/></g>`);
    body.push(cap(242, y + 16, `NIC${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="192" y1="${y + 12}" x2="202" y2="${y + 12}"/>`);
    body.push(`<g class="dia-node dia-node-cache"><rect x="420" y="${y}" width="80" height="24" rx="6"/></g>`);
    body.push(cap(460, y + 16, `NIC${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<g class="dia-node dia-node-attn"><rect x="510" y="${y}" width="140" height="24" rx="6"/></g>`);
    body.push(cap(580, y + 16, `GPU${k}`, { mono: true, size: 9, anchor: 'middle' }));
    body.push(`<line class="dia-edge" x1="500" y1="${y + 12}" x2="510" y2="${y + 12}"/>`);
  }
  // 跨机同号 rail（rail 0 / rail 3 两条示例边）
  [[94, 0.4, 'rail 0 leaf', 86], [184, 0.8, 'rail 3 leaf', 176]].forEach(([y, delay, lab, ly]) => {
    body.push(`<path class="dia-edge strong" d="M 282 ${y} H 420"/>`);
    body.push(pathPulse(`M 282 ${y} H 420`, { dur: 1.6, delay }));
    body.push(arrowHead(420, y, 1, 0));
    body.push(cap(351, ly, lab, { size: 8, anchor: 'middle' }));
  });
  body.push(cap(351, 128, '同号 rail 跨机', { size: 9, anchor: 'middle' }));
  body.push(cap(351, 144, '1 交换跳', { size: 9, anchor: 'middle' }));
  body.push(cap(351, 208, '50 GB/s/NIC', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(176, 238, '域内走 NVSwitch：有效 370.8 GB/s（18 links × 20.6）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(176, 254, '8 GPU 经 4 颗 NVSwitch 全互连成单域（示意 4 对）', { size: 8, anchor: 'middle' }));
  body.push(cap(544, 238, '节点出口 8×50 = 400 GB/s', { size: 8.5, anchor: 'middle' }));
  body.push(cap(544, 254, '每 GPU 一张 NIC 各挂独立 rail', { size: 8, anchor: 'middle' }));

  const b1 = node({ id: 'b1', x: 36, y: 276, w: 200, h: 44, role: 'attn', title: 'β_in = 1/370.8 s/GB', sub: '域内（有效）', mono: true, titleSize: 11, subSize: 8.5 });
  const b2 = node({ id: 'b2', x: 256, y: 276, w: 200, h: 44, role: 'data', title: 'β_out = 1/50 s/GB', sub: '跨机 NIC 线速', mono: true, titleSize: 11, subSize: 8.5 });
  const b3 = node({ id: 'b3', x: 476, y: 276, w: 208, h: 44, role: 'norm', title: '370.8/50 = 7.4×', sub: 'raw 450/50 = 9× · 时间账用有效', mono: true, titleSize: 11, subSize: 8 });
  nodes.push(b1, b2, b3); body.push(b1.svg, b2.svg, b3.svg);

  body.push(cap(36, 344, '收敛比 r_sub = 1 全二分也抹不平数量级差 —— 跨机流量必下 NIC 过交换机；rail 对齐要求每节点 rank 占连续本地 GPU 编号', { size: 9.5 }));
  body.push(cap(36, 362, '放置目标系数来源此表（recap gpu 7.2/10.1，不重推）；域内注入 8×450 = 3600 GB/s vs 出口 400 仍 9×', { size: 9.5 }));

  return scene(720, 378, body, { label: 'fabric recap：两节点各 8 GPU 经 NVSwitch 全互连，每 GPU 一张 NIC 挂独立 rail，跨机同号 rail 一跳 50 GB/s；域内有效 370.8 对跨机 50 得 7.4 倍，放置目标系数来源' }).svg();
}

/* ============================================================
 * 2.3 §5（afterHeading）— 放置环代价：域内 vs 4+4 拆分（7.4×）
 * ============================================================ */
function placementRingCost() {
  const UID = 'c2f';
  const body = [];
  const nodes = [];
  const ring = (cx, cy, r) => Array.from({ length: 8 }, (_, k) => {
    const a = (-90 + 45 * k) * Math.PI / 180;
    return [+(cx + r * Math.cos(a)).toFixed(1), +(cy + r * Math.sin(a)).toFixed(1)];
  });

  body.push(cap(36, 24, '放置只换位置不多要卡：n=8 · M=1 GB ring —— 域内 4.72 ms vs 4+4 拆分 35 ms（7.4×）', { size: 12, color: 'var(--ink-soft)' }));

  body.push(zone({ x: 36, y: 52, w: 268, h: 200, label: '域内放置（单 NVLink 域）' }));
  body.push(zone({ x: 404, y: 52, w: 280, h: 200, label: '4+4 拆分（节点 A + 节点 B）' }));

  // 左环：8 rank 全域内
  const L = ring(170, 158, 66);
  const lPath = 'M ' + L.map((p) => p.join(' ')).join(' L ') + ' Z';
  body.push(`<path class="dia-edge strong" d="${lPath}"/>`);
  body.push(pathPulse(lPath, { dur: 2.6, delay: 0.2 }));
  L.forEach(([x, y], k) => {
    body.push(`<circle cx="${x}" cy="${y}" r="13" fill="#f9eeea" stroke="#cf9d92" stroke-width="1.2"/>`);
    body.push(cap(x, y + 3, String(k), { mono: true, size: 8, anchor: 'middle' }));
  });

  // 右环：A0→A1→A2→A3→B3→B2→B1→B0→A0，两条跨域边
  const R = ring(544, 158, 66);
  const rLabels = ['A0', 'A1', 'A2', 'A3', 'B3', 'B2', 'B1', 'B0'];
  for (let k = 0; k < 8; k++) {
    const [x1, y1] = R[k], [x2, y2] = R[(k + 1) % 8];
    const cross = k === 3 || k === 7;
    body.push(`<line class="dia-edge${cross ? ' strong' : ''}" x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}"${cross ? ' stroke="var(--seal)"' : ''}/>`);
    if (cross) body.push(pathPulse(`M ${x1} ${y1} L ${x2} ${y2}`, { dur: 1.4, delay: k === 3 ? 0.8 : 1.2 }));
  }
  R.forEach(([x, y], k) => {
    const isA = k < 4;
    body.push(`<circle cx="${x}" cy="${y}" r="13" fill="${isA ? '#f9eeea' : '#ecf0f6'}" stroke="${isA ? '#cf9d92' : '#aebcd2'}" stroke-width="1.2"/>`);
    body.push(cap(x, y + 3, rLabels[k], { mono: true, size: 7.5, anchor: 'middle' }));
  });
  body.push(cap(622, 220, 'rail 3', { mono: true, size: 7.5 }));
  body.push(cap(472, 98, 'rail 0', { mono: true, size: 7.5, anchor: 'end' }));

  body.push(cap(354, 150, '7.4×', { size: 16, anchor: 'middle', color: 'var(--seal-deep)', weight: '700' }));
  body.push(cap(354, 170, '= 370.8/50', { mono: true, size: 9, anchor: 'middle' }));

  body.push(cap(170, 272, 'T = 1.75/370.8 ≈ 4.72 ms', { mono: true, size: 10, anchor: 'middle', weight: '650' }));
  body.push(cap(170, 288, '跨域边 0 · 跨机字节 0', { size: 8.5, anchor: 'middle' }));
  body.push(cap(544, 272, 'T = 1.75/50 = 35 ms', { mono: true, size: 10, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(544, 288, '跨域边 2 × 1.75 GB = 3.5 GB（两 rail 并行）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(360, 316, 'ring 每边流量 2(n−1)/n · M = 1.75 GB（recap training 4.1）；墙上时间由最慢边决定（式 2 max 口径）', { size: 9, anchor: 'middle' }));

  const p1 = node({ id: 'p1', x: 36, y: 344, w: 316, h: 52, role: 'norm', title: '命题 1：n ≤ C_dom 且某域空闲 ≥ n', sub: '域内放置零跨域（满 packing 前提）', titleSize: 10.5, subSize: 8.5 });
  const p2 = node({ id: 'p2', x: 368, y: 344, w: 316, h: 52, role: 'proj', title: '命题 2：n > C_dom → 跨域边 ≥ k', sub: 'contiguous 达界：n=16、C_dom=8 → k_min=2、边 2', titleSize: 10.5, subSize: 8 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);

  body.push(cap(36, 416, 'swap 局部最优：AABBAABB 跨域边 4、无改进单对 swap（AAAABBBB=2 全局最优）；ABABABAB=8、swap 0↔3 → 4', { mono: true, size: 9 }));
  body.push(cap(36, 434, '三反例收窄论断：满 packing 不可行 / 作业大于域 / 成对 swap 卡死 —— 交换论证用「整块搬移」而非「成对 swap」', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 450, body, { label: '放置环代价：8 rank 单域环全走 NVSwitch 得 4.72 ms，4+4 拆分两条跨域边各 1.75 GB 走 NIC 得 35 ms，比值 7.4 倍；命题 1 满 packing 零跨域、命题 2 contiguous 达界、swap 局部最优反例' }).svg();
}

/* ============================================================
 * 2.4 §3（block 0）— DRF 终态份额图：9 CPU/18 GB 例（论文 Fig 3 重绘）
 * ============================================================ */
function drfDominantShare() {
  const UID = 'c2g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'DRF 终态份额图（9 CPU + 18 GB，论文 Fig 3 重绘）：A 看内存、B 看 CPU —— 两条主导份额拉平到 2/3', { size: 12, color: 'var(--ink-soft)' }));

  body.push(cap(36, 44, 'progressive filling（并列取 B 先，复现 Table 1）：', { size: 9.5 }));
  const steps = [['① B', 'proj'], ['② A', 'attn'], ['③ A', 'attn'], ['④ B', 'proj'], ['⑤ A', 'attn']];
  steps.forEach(([t, role], i) => {
    const n = node({ id: `st${i}`, x: 36 + i * 78, y: 52, w: 70, h: 28, role, title: t, mono: true, titleSize: 10.5 });
    nodes.push(n); body.push(n.svg);
  });
  body.push(cap(436, 70, '→ CPU 9/9 饱和，停', { size: 9.5 }));

  // 份额轴：x180..660 = 0..1，每格 1/18 = 26.7px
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
  rows.forEach(([lab, v, tone, val, dom], i) => {
    const y = 120 + i * 38;
    body.push(cap(170, y + 15, lab, { size: 9.5, anchor: 'end' }));
    const w = v * AW;
    body.push(`<rect class="dia-bar dia-bar-${tone}${dom ? ' sig-bar' : ''}"${dom ? ` style="--i:${(0.4 + i * 0.4).toFixed(1)}"` : ''} x="${AX}" y="${y}" width="${w.toFixed(1)}" height="22" rx="3"/>`);
    body.push(cap(AX + w + 8, y + 15, val, { mono: true, size: 9, color: dom ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(500, 282, '主导份额 s_A = s_B = 2/3', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));

  const ra = node({ id: 'ra', x: 36, y: 300, w: 316, h: 52, role: 'attn', title: 'A：3 任务 ⟨3 CPU, 12 GB⟩', sub: 's_A = max(3/9, 12/18) = 2/3（内存主导）', mono: true, titleSize: 11.5, subSize: 8.5 });
  const rb = node({ id: 'rb', x: 368, y: 300, w: 316, h: 52, role: 'proj', title: 'B：2 任务 ⟨6 CPU, 2 GB⟩', sub: 's_B = max(6/9, 2/18) = 2/3（CPU 主导）', mono: true, titleSize: 11.5, subSize: 8.5 });
  nodes.push(ra, rb); body.push(ra.svg, rb.svg);

  body.push(cap(36, 376, 'LP 交叉验证（式 2）：max(x,y) s.t. x+3y≤9、4x+y≤18、2x/9=y/3 → y=2x/3，CPU 先绑定 x=3、y=2（内存 14/18）', { mono: true, size: 9.5 }));
  body.push(cap(36, 394, '加权 DRF（share 口径）：s̃_i = max_j(u_ij/w_ij)，u_ij=a_ij/c_j；w_A=1、w_B=2 → x=1.8、y=2.4，s_A 0.4 / s_B 0.8（比 = 权重比），s̃ 均衡 0.4', { size: 9 }));
  body.push(cap(36, 412, '误用分配量 a_ij/w_ij 得 x=1、y=8/3 与均衡矛盾 —— 加权作用于份额；平台旋钮：Kueue fairSharing.weight / Volcano queue weight', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 428, body, { label: 'DRF 终态份额：progressive filling 五步 B A A B A，A 内存份额 12/18 与 B CPU 份额 6/9 两条主导份额拉平到 2/3，CPU 饱和内存 14/18；LP 交叉验证 x=3 y=2，加权 DRF 按份额加权' }).svg();
}

/* ============================================================
 * 2.4 §4（afterHeading）— DRF 五性质 + 三用户均衡反例
 * ============================================================ */
function drfFiveProperties() {
  const UID = 'c2h';
  const body = [];

  body.push(cap(36, 24, 'DRF 五性质：一个「主导份额」标量同时回答分多少公平 / 谎报有没有用 / 会不会浪费', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['sharing incentive', 'Thm 10', '主导资源 ≥ 1/n_user', '共享不差于独占分区', 'norm'],
    ['主导份额均衡', 'Thm 13', 's_i = s_j', '需严格正需求', 'attn'],
    ['envy-free', 'Thm 11', '无人偏好', '别人的分配', 'proj'],
    ['Pareto efficient', 'Thm 9', '不降他人', '就无法再改进', 'proj'],
    ['strategy-proof', 'Thm 12', '谎报需求', '无益', 'norm'],
  ];
  cards.forEach(([name, thm, d1, d2, role], i) => {
    const x = 36 + i * 132, y = 52;
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="${y}" width="124" height="88" rx="12"/></g>`);
    body.push(cap(x + 12, y + 20, name, { size: 10.5, weight: '650', color: 'var(--ink)' }));
    body.push(cap(x + 12, y + 38, thm, { mono: true, size: 8.5 }));
    body.push(cap(x + 12, y + 58, d1, { size: 8 }));
    body.push(cap(x + 12, y + 72, d2, { size: 8 }));
  });
  body.push(cap(36, 162, '统一证明工具：continuous progressive filling —— 缩放 D_i/σ_i，所有活跃用户主导份额同速率 ε 增长，饱和即冻结（Appendix A.1）', { size: 9.5 }));

  // 三用户反例
  body.push(zone({ x: 36, y: 184, w: 648, h: 130, label: '均衡条件反例（三用户，9 CPU/18 GB —— 两用户不足以暴露）' }));
  const demands = [
    ['da', 52, 'A ⟨1 CPU, 4 GB⟩', 'data'],
    ['db', 214, 'B ⟨3 CPU, 0 GB⟩', 'attn'],
    ['dc', 376, 'C ⟨0 CPU, 1 GB⟩', 'proj'],
  ];
  demands.forEach(([id, x, t, role]) => {
    body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="214" width="150" height="36" rx="8"/></g>`);
    body.push(cap(x + 75, 236, t, { mono: true, size: 10, anchor: 'middle' }));
  });
  // 终态主导份额 mini bars（1/2 vs 3/4 vs 1/2）
  body.push(`<line class="dia-edge dash" x1="552" y1="234" x2="664" y2="234"/>`);
  body.push(cap(668, 230, '1/2', { mono: true, size: 7.5, anchor: 'end' }));
  [['A', 560, 30, 'soft'], ['B', 596, 45, 'seal'], ['C', 632, 30, 'soft']].forEach(([lab, x, h, tone]) => {
    body.push(`<rect class="dia-bar dia-bar-${tone}" x="${x}" y="${264 - h}" width="24" height="${h}" rx="3"/>`);
    body.push(cap(x + 12, 278, `${lab} ${h === 45 ? '3/4' : '1/2'}`, { mono: true, size: 7.5, anchor: 'middle', color: h === 45 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 272, '内存先饱和：份额同涨到 1/2 时内存 18/18 用尽（A 9 + C 9），CPU 仅 27/4', { mono: true, size: 9 }));
  body.push(cap(52, 290, 'B 零内存需求 → 不受饱和约束，续占剩余 9/4 CPU：s_B = (27/4)/9 = 3/4 > s_A = s_C = 1/2', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(52, 306, '两用户 A⟨1,4⟩/B⟨3,0⟩ 时 CPU 先饱和、均衡仍成立 —— 须零 CPU 需求的 C 先耗尽内存才暴露续涨', { size: 8 }));

  body.push(cap(36, 338, '四必需性质 ↔ 平台故障模式：sharing incentive = 性能隔离下界（否则租户要求物理分池）· strategy-proof = 堵需求谎报', { size: 9.5 }));
  body.push(cap(36, 356, 'envy-free = 横向公平感 · Pareto = 不浪费；Table 2：asset fairness 缺 sharing incentive、CEEI 缺 strategy-proof，唯 DRF 全满足', { size: 9.5 }));
  body.push(cap(36, 374, 'resource monotonicity 不在五性质（Thm 6 不可能性）：内存 18→36 GB 使 B 2→1.5 任务 —— 扩容不承诺人人受益', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 392, 'population monotonicity（Thm 14）严格正需求下成立：租户退租不损害在租租户 —— 与 resource monotonicity 方向相反勿混', { size: 9.5 }));

  return scene(720, 408, body, { label: 'DRF 五性质卡片：sharing incentive、主导份额均衡、envy-free、Pareto、strategy-proof 及论文定理编号；三用户反例中内存先饱和，零内存需求的 B 续涨到 3/4 破坏均衡，两用户不足以暴露' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/01-gang-scheduling-volcano',
    replacesBlock: 0,
    title: 'gang 死锁见证：Σ(k_i−1) ≥ C_cap（C_cap=2 两作业）+ 串行化账',
    svg: gangDeadlockWitness,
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
    title: 'fabric/rail recap：域内 370.8 vs 跨机 50 GB/s = 7.4×（有效口径）',
    svg: fabricRailRecap,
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
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    replacesBlock: 0,
    title: 'DRF 主导份额：9 CPU/18 GB 例 s_A = s_B = 2/3（加权 share 口径）',
    svg: drfDominantShare,
  },
  {
    dim: 'cluster',
    slug: '02-batch-scheduling/04-fair-sharing-multi-tenancy',
    afterHeading: /^## 4\. /,
    title: 'DRF 五性质 + 三用户均衡反例（s_B 3/4 > s_A = s_C 1/2）',
    svg: drfFiveProperties,
  },
];
