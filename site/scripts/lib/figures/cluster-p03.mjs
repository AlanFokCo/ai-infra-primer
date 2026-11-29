// cluster P3（03-training-orchestration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；风格基准 cluster-p01.mjs（纸面手稿 + 朱砂印章红）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-cell --i ≤ 2.6。
// 图晚于章 fix（W2 章 fix 闭环后产图）：caption 与章正文同步——
// 五层链 TrainJob→Runtime→JobSet→Job→Pod / JobSet 六 alpha gate 默认关（TLSOptions GA 锁 true 除外）/
// 无顶层 restartPolicy（failurePolicy.restartStrategy 三档）/ 事件流存活 9 对 4 / 290 pods/s@15k /
// 弹性 barrier 不对称（凑齐 max 立即、未凑齐等 last_call 30s）/ R_event 48.6 vs 113.6（界 ≥65s）/
// checkpoint 逐跳 D2H 7ms / NIC 56ms / 存储 2.8s（瓶颈跳）/ J*≈27.3（27 可持续 28 发散）/
// NVSentinel 熔断 5min 窗 50% / 数千万健康事件/月 / R 六环 295s（R 主导 2.95% vs 0.39%）。
// census：3.1 block0 五层编译链；3.2 block0 三层执行结构；3.3 block0 存储路径逐跳 / block1 续训流水线；
//         3.4 block0 NVSentinel 全链。（3.1 block1 事件序 / 3.2 block1 TODO / block2 四步规程 = code 豁免）
// 签名插入：3.1 §6 预算传播 / 3.2 §4 rendezvous 重建账 / 3.3 §5 争用窗口 / 3.4 §7 R 六环。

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
 * 3.1 §2（block 0）— v2 五层编译链：TrainJob→Runtime→JobSet→Job→Pod
 * ============================================================ */
function trainJobCompileChain() {
  const UID = 'c3a';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'v2 五层编译链：一份声明 16 rank 的 yaml 逐层翻译成 Pod —— 调谐循环是 level-triggered 对账', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', 48, 'TrainJob（用户面 · namespace-scoped）', 'spec.trainer.numNodes=2 · runtimeRef 指向模板', 'proj'],
    ['s1', 118, 'ClusterTrainingRuntime（集群级模板）', 'mlPolicy.torch + template.spec.replicatedJobs', 'op'],
    ['s2', 188, 'JobSet（jobset.x-k8s.io/v1alpha2）', 'replicatedJobs[node] replicas=2 · failurePolicy', 'data'],
    ['s3', 258, 'Job ×2（Indexed completionMode）', '每 Job 1 Pod · headless Service 自动建 DNS', 'attn'],
    ['s4', 328, 'Pod ×2（形态 P1：每 Pod 8 GPU）', '调度器绑卡 · 容器内 torchrun 拉起进程', 'norm'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 340, h: 44, role, title, sub, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  const notes = [
    'runtimeRef（apiGroup/kind/name）· TrainingRuntime 是 ns 级模板',
    '控制器对账：期望 vs 实际，numNodes 2→3 下一轮补建一个 Job',
    'v2 编译产物 = JobSet + LeaderWorkerSet 底座（LWS v1.0.0）',
    '注入 PET_NNODES=2 / PET_NPROC_PER_NODE=8',
    'PET_NODE_RANK / PET_MASTER_ADDR / PET_MASTER_PORT',
  ];
  for (let i = 0; i < 4; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].bottom, portTo: steps[i + 1].top, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(steps[i + 1].top[0], steps[i + 1].top[1], 0, 1));
    body.push(cap(392, 105 + i * 70, notes[i], { size: 8.5 }));
  }
  body.push(cap(392, 352, 'torchrun 读 PET_* 完成静态 rendezvous', { size: 9.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(392, 368, '8 进程 × 2 节点 = 16 rank', { mono: true, size: 9.5 }));

  body.push(cap(36, 400, 'v1 对照：PyTorchJob 控制器不经 JobSet，按 pytorchReplicaSpecs 直接建 Pod + headless Service', { size: 9.5 }));
  body.push(cap(36, 418, '注入 MASTER_ADDR / WORLD_SIZE / RANK / PET_*；两条链在 Pod 跑起来后等价，差别全在失败语义（§5）与弹性接口（3.2：v2 尚不支持）', { size: 9.5 }));
  body.push(cap(36, 436, '内置 *-distributed 模板五个：torch / deepspeed / jax / mlx / xgboost（v2.4.0）；training-operator 已 301 → kubeflow/trainer', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 452, body, { label: 'v2 五层编译链：TrainJob 经 runtimeRef 指向 ClusterTrainingRuntime 模板，控制器调谐编译成 JobSet，replicatedJobs 展开两个 Indexed Job 各一个 Pod，注入 PET 五环境变量后 torchrun 拉起 8 进程乘 2 节点共 16 rank；v1 PyTorchJob 直接建 Pod 对照' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— failurePolicy 预算传播：事件流存活 9 对 4
 * ============================================================ */
function failurePolicyBudget() {
  const UID = 'c3b';
  const body = [];
  const nodes = [];
  const EV = 'M M F M F M F M F M F M M M M'.split(' ');

  body.push(cap(36, 24, 'failurePolicy 预算传播：M 维护驱逐不计预算 · F 普通故障计预算 —— 有联动活 9 个事件 vs 无联动活 4 个（b=3）', { size: 12, color: 'var(--ink-soft)' }));

  // 有联动 lane
  body.push(zone({ x: 36, y: 44, w: 648, h: 122, label: '有 PodFailurePolicy 联动：DisruptionTarget → reason=PodFailurePolicy → AndIgnoreMaxRestarts（M 免费）' }));
  EV.forEach((e, i) => {
    const x = 52 + i * 41;
    const failed = i === 8;
    const role = e === 'F' ? 'attn' : 'data';
    body.push(`<g class="dia-node dia-node-${role} sig-cell" style="--i:${(i * 0.12).toFixed(2)}"><rect x="${x}" y="76" width="36" height="26" rx="6"${failed ? ' stroke="var(--seal)" stroke-width="1.8"' : ''}/>` +
      `<text class="dia-sub dia-mono" x="${x + 18}" y="93" text-anchor="middle" font-size="9.5"${failed ? ' style="fill:var(--seal-deep)" font-weight="700"' : ''}>${e}</text></g>`);
    body.push(cap(x + 18, 114, String(i + 1), { mono: true, size: 7, anchor: 'middle' }));
    if (e === 'F' && i <= 8) body.push(cap(x + 18, 128, i === 8 ? 'c≥3' : `c=${i === 2 ? 1 : i === 4 ? 2 : 3}`, { mono: true, size: 7.5, anchor: 'middle', color: i === 8 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 152, '第 3/5/7 个事件各重启一次（c=1,2,3）· 第 9 个事件（第 4 次 F）命中 c≥3 → Failed · 已发生的 5 次 M 全部免费重启', { size: 8.5 }));

  // 无联动 lane
  body.push(zone({ x: 36, y: 182, w: 648, h: 106, label: '无联动（M 也计预算）' }));
  EV.forEach((e, i) => {
    const x = 52 + i * 41;
    const dead = i >= 4;
    const failed = i === 3;
    if (dead) {
      body.push(`<rect class="dia-mx-off" x="${x}" y="212" width="36" height="26" rx="6"/>`);
      body.push(cap(x + 18, 229, e, { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    } else {
      const role = e === 'F' ? 'attn' : 'data';
      body.push(`<g class="dia-node dia-node-${role}"><rect x="${x}" y="212" width="36" height="26" rx="6"${failed ? ' stroke="var(--seal)" stroke-width="1.8"' : ''}/>` +
        `<text class="dia-sub dia-mono" x="${x + 18}" y="229" text-anchor="middle" font-size="9.5"${failed ? ' style="fill:var(--seal-deep)" font-weight="700"' : ''}>${e}</text></g>`);
      body.push(cap(x + 18, 250, i === 3 ? 'c≥3' : `c=${i + 1}`, { mono: true, size: 7.5, anchor: 'middle', color: failed ? 'var(--seal-deep)' : undefined }));
    }
    body.push(cap(x + 18, 262, String(i + 1), { mono: true, size: 7, anchor: 'middle' }));
  });
  body.push(cap(216, 250, '第 4 个事件（一次 M）命中 c≥3 → Failed · 余下 7 次 M 与 4 次 F 没机会发生', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 278, '存活事件数 9 对 4（比值 2.25）：把计划内中断从重试预算摘出去 = 预算全留给真正的意外故障（goodput 动机 → 8.2）', { size: 9 }));

  const a1 = node({ id: 'a1', x: 36, y: 304, w: 300, h: 52, role: 'norm', title: '重建放大 A = J = 2（式 3）', sub: 'RestartJobSet 16 Pod vs RestartJob 8 Pod（形态 P2）', mono: true, titleSize: 11.5, subSize: 8 });
  const a2 = node({ id: 'a2', x: 368, y: 304, w: 316, h: 52, role: 'attn', title: '290 pods/s @15k 节点（调度吞吐下界）', sub: '16 Pod≈0.055 s · 1000 Pod≈3.45 s · 12 万 Pod≈413.8 s', titleSize: 10.5, subSize: 8 });
  nodes.push(a1, a2); body.push(a1.svg, a2.svg);
  body.push(edge(a1, a2, { nodes, pulse: true, dur: 1.3, delay: 1.6, uid: UID, eid: 'a' }));
  body.push(arrowHead(a2.left[0], a2.left[1], 1, 0));

  body.push(cap(36, 384, '预算判据 c≥b（failure_policy.go:236）：计预算动作 c→c+1，不计预算保持 c —— 第 b+1 次计预算失败 → 终态 Failed（ReachedMaxRestarts）', { size: 9.5 }));
  body.push(cap(36, 402, 'RestartJob 受 alpha gate 默认关：六 gate 全部 Default:false（TLSOptions GA 锁 true 除外）—— 默认只有 RestartJobSet 可用', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 420, 'InPlaceRestart / RestartJob / ElasticJobSet / ExecutionAttemptsTracking / JobSetActiveDeadlineSeconds / JobSetWorkloadAwareSchedulingAPI', { mono: true, size: 7.5 }));
  body.push(cap(36, 438, '无顶层 restartPolicy：重启策略写在 failurePolicy.restartStrategy —— Recreate（默认）/ BlockingRecreate / InPlaceRestart 三档', { size: 9.5 }));

  return scene(720, 454, body, { label: '预算传播事件流：十五个事件 M M F M F M F M F M F M M M M，有 PodFailurePolicy 联动时只有 F 计预算，作业活到第九个事件共八次重启；无联动时第四个事件一次 M 就命中 c 大于等于 3 终态 Failed；重建放大 A 等于 J 等于 2，调度吞吐 290 pods 每秒' }).svg();
}

/* ============================================================
 * 3.2 §2（block 0）— torch elastic 三层执行结构
 * ============================================================ */
function elasticThreeLayer() {
  const UID = 'c3c';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'torch elastic 三层执行结构：job manager 管节点增删 · agent 管进程重启 · rendezvous 管成员一致', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', 48, 'job manager（平台层）', 'K8S 控制器 / Ray / Slurm：增删节点 · gang 失败或换节点', 'proj'],
    ['s1', 124, 'elastic agent（每节点一个进程）', 'torchrun 即其入口：监控 local worker group · 崩溃重启', 'op'],
    ['s2', 200, 'rendezvous backend', 'c10d TCPStore（推荐）/ etcd-v2 / etcd（Legacy）', 'data'],
    ['s3', 276, 'local worker group', '每节点 nproc-per-node 个训练进程 · RANK/WORLD_SIZE 由 agent 注入', 'norm'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 340, h: 48, role, title, sub, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 3; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].bottom, portTo: steps[i + 1].top, pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(steps[i + 1].top[0], steps[i + 1].top[1], 0, 1));
  }
  body.push(cap(392, 100, '节点离开/到达 → 通知全组 → 触发 re-rendezvous', { size: 8.5 }));
  body.push(cap(392, 116, 'worker failure k≤n → 全组停止重启（至 max_restarts）', { size: 8.5 }));
  body.push(cap(392, 176, '五性质：Barrier / Exclusivity / Consistency /', { size: 8.5 }));
  body.push(cap(392, 192, 'Fault-tolerance / Shared KV store', { size: 8.5 }));
  body.push(cap(392, 208, 'rank 不稳定：re-rendezvous 后同一节点可能拿不同 rank', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(392, 252, '超时默认：join 600 s / last_call 30 s / close 30 s', { mono: true, size: 8.5 }));
  body.push(cap(392, 268, '心跳 5 s × 3 → 失效判定上界 15 s', { mono: true, size: 8.5 }));
  body.push(cap(392, 324, 'TORCHELASTIC_RESTART_COUNT / MAX_RESTARTS / RUN_ID', { mono: true, size: 8 }));
  body.push(cap(392, 340, '平台读这三个值做重启预算监控（与 3.1 JobSet 计数器同构）', { size: 8.5 }));

  body.push(cap(36, 372, 'scale-up 与 scale-down 一样：全部存量 worker 停止、组新 WorkerGroup、新 RANK/WORLD_SIZE —— 不是增量加删', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 390, '官方逐字「all existing workers are stopped」；脚本契约 load_checkpoint → initialize → train → save_checkpoint', { size: 9.5 }));
  body.push(cap(36, 408, '禁硬编 RANK/WORLD_SIZE，LOCAL_WORLD_SIZE 同构；etcd 标 Legacy 将移除（PyTorch 2.15），v1 rdzvBackend 枚举仍留三值', { size: 9.5 }));

  return scene(720, 424, body, { label: 'torch elastic 三层结构：job manager 平台层增删节点并决定 gang 失败或换节点，elastic agent 每节点监控 worker group 并参与 rendezvous，backend c10d 推荐完成成员名单与 rank 分配，local worker group 由 agent 注入环境变量；扩容缩容均全停存量 worker' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— 弹性 rendezvous 重建：scale 事件→全停→重协商→读档
 * ============================================================ */
function rendezvousRebuildAccount() {
  const UID = 'c3d';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '弹性 rendezvous 重建：每次成员变化 = 全组重启 + 重新协商 + 读档 —— 弹性省的是「存量 Pod 不重建」这一段', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['e0', 'scale 事件', '抢占 / 维护驱逐 / HPA', 'attn'],
    ['e1', '存量 worker 全停', 't_stop = 5 s', 'op'],
    ['e2', 're-rendezvous', '新 RANK / WORLD_SIZE', 'proj'],
    ['e3', '按新网格读档', 't_load = 5.6 s（DCP）', 'data'],
    ['e4', 'NCCL 重建', 't_comm = 8 s', 'norm'],
  ].map(([id, title, sub, role], i) => {
    const n = node({ id, x: 36 + i * 134, y: 48, w: 122, h: 52, role, title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 4; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `e${i}` }));
    body.push(arrowHead(steps[i + 1].left[0], steps[i + 1].left[1], 1, 0));
  }
  body.push(cap(360, 122, '全局游标不动 → exactly-once 续训 · 优化器热 → 免 warmup（recap training 7.4 §5）', { size: 8.5, anchor: 'middle' }));

  // 两条 R_event 账条（式 1 五段）
  body.push(cap(36, 152, 'R_event = t_stop + t_rdzv + t_pod + t_load + t_comm（式 1）—— 章脊 8B · 112 GB ckpt · BW_load 20 GB/s（教学）', { size: 9.5 }));
  body.push(cap(36, 176, '缩容 4→2 节点（未凑齐 max）', { size: 9 }));
  body.push(bars({ x: 250, y: 164, h: 18, unit: 3.2, segs: [{ w: 5, tone: 'soft' }, { w: 30, tone: 'seal' }, { w: 0.01, tone: 'soft' }, { w: 5.6, tone: 'warm' }, { w: 8, tone: 'ink' }] }));
  body.push(cap(430, 176, '5 + 30 + 0 + 5.6 + 8 = 48.6 s', { mono: true, size: 9.5, weight: '650' }));
  body.push(cap(36, 206, '扩容 2→4 节点（凑齐 max，立即）', { size: 9 }));
  body.push(bars({ x: 250, y: 194, h: 18, unit: 3.2, segs: [{ w: 5, tone: 'soft' }, { w: 0.01, tone: 'seal' }, { w: 95, tone: 'seal' }, { w: 5.6, tone: 'warm' }, { w: 8, tone: 'ink' }] }));
  body.push(cap(640, 206, '113.6 s', { mono: true, size: 9.5, weight: '650' }));
  body.push(cap(250, 232, 'stop 5 · rdzv（barrier）· pod 95（新增 Pod 就绪：调度 20+镜像 60+启动 15）· load 5.6 · comm 8', { size: 8 }));
  body.push(cap(36, 252, 'barrier 不对称：凑齐 max 立即完成（t_rdzv≈0）；只达 min 须等 last_call_timeout 30 s —— 缩容到非 max 比扩到 max 多付等待', { size: 9, color: 'var(--seal-deep)' }));

  const p1 = node({ id: 'p1', x: 36, y: 272, w: 316, h: 52, role: 'norm', title: '命题 1：R_full − R_elastic ≥ t_pod − t_lc', sub: '95 − 30 = 65 s（表中实际差恰 65，界取等）', mono: true, titleSize: 11, subSize: 8.5 });
  const p2 = node({ id: 'p2', x: 368, y: 272, w: 316, h: 52, role: 'attn', title: '扩容不省：仍付 t_pod = 95 s', sub: '弹性收益集中在缩容与存量故障（113.6 对 113.6）', titleSize: 11, subSize: 8.5 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);

  body.push(cap(36, 352, 'goodput 账（式 4，τ_ckpt=300 s · λ_scale=1/3600 s⁻¹，编排事件率非硬件故障率）：', { size: 9.5 }));
  body.push(cap(36, 370, '弹性 G = 94.48%（1−G = 198.6/3600 = 5.52%）· 非弹性 G = 92.68% —— 弹性高 1.81 个百分点', { mono: true, size: 9.5 }));
  body.push(cap(36, 388, '预知缩容先存档：丢失工作 τ_ckpt/2 = 150 s → ~0，浪费率只剩 48.6/3600 = 1.35%，G = 98.65%（与 3.3 的第一个联动点）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 406, '两笔独立的账：R_event 是恢复动作占用时间，τ_ckpt/2 是重算丢失进度时间 —— 压 R 靠免 Pod 重建，压丢失靠缩短 τ_ckpt，两个旋钮不能互替', { size: 9.5 }));

  return scene(720, 422, body, { label: '弹性 rendezvous 重建流水线：scale 事件触发存量 worker 全停、re-rendezvous 分配新 rank、按新网格加载 checkpoint、NCCL 重建后续训；缩容 48.6 秒对扩容 113.6 秒，命题 1 弹性时间界大于等于 65 秒，预知缩容先存档 goodput 升到 98.65%' }).svg();
}

/* ============================================================
 * 3.3 §4（block 0）— checkpoint 存储路径逐跳：D2H / NIC / 存储 fabric
 * ============================================================ */
function ckptStoragePath() {
  const UID = 'c3e';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'checkpoint 存储路径逐跳分解：D2H 每卡专属可并行 · 存储 fabric 全 fleet 共享 —— 瓶颈跳是存储（命题 1）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 42, '章脊 Llama-3 405B · 16384 卡 · B_ckpt = 14N ≈ 5.7 TB · 每卡分片 0.35 GB（pinned D2H 50 GB/s 为教学值）', { size: 9 }));

  const g = node({ id: 'g', x: 36, y: 72, w: 140, h: 56, role: 'attn', title: 'GPU HBM', sub: '每卡 0.35 GB', titleSize: 12, subSize: 8.5 });
  const c = node({ id: 'c', x: 232, y: 72, w: 150, h: 56, role: 'cache', title: 'CPU pinned buffer', sub: 'staging 暂存 · 每节点 2.8 GB', titleSize: 10.5, subSize: 7.5 });
  const f = node({ id: 'f', x: 438, y: 72, w: 130, h: 56, role: 'proj', title: '存储 fabric', sub: '全 fleet 共享 2 TB/s', titleSize: 11, subSize: 7.5 });
  const s = node({ id: 's', x: 624, y: 72, w: 60, h: 56, role: 'norm', title: 'SSD', sub: '条带/副本', titleSize: 11, subSize: 7 });
  nodes.push(g, c, f, s); body.push(g.svg, c.svg, f.svg, s.svg);

  body.push(edge(g, c, { nodes, pulse: true, strong: true, dur: 1.2, delay: 0, uid: UID, eid: 'h1' }));
  body.push(arrowHead(c.left[0], c.left[1], 1, 0));
  body.push(cap(204, 66, '跳1 D2H', { size: 8.5, anchor: 'middle' }));
  body.push(edge(c, f, { nodes, pulse: true, strong: true, dur: 1.2, delay: 0.5, uid: UID, eid: 'h2' }));
  body.push(arrowHead(f.left[0], f.left[1], 1, 0));
  body.push(cap(410, 66, '跳2 NIC', { size: 8.5, anchor: 'middle' }));
  body.push(edge(f, s, { nodes, pulse: true, strong: true, dur: 1.2, delay: 1.0, uid: UID, eid: 'h3' }));
  body.push(arrowHead(s.left[0], s.left[1], 1, 0));
  body.push(cap(596, 66, '跳3 盘', { size: 8.5, anchor: 'middle' }));

  // 逐跳账行
  const rows = [
    ['跳1 PCIe Gen5 x16 pinned', '0.35/50 ≈ 7 ms/卡', '每卡专属 · 聚合 16384×50 = 819 TB/s', '理论 64 GB/s 下约 5.4 ms'],
    ['跳2 节点 NIC 上传', '2.8/50 ≈ 56 ms/节点', '每节点专属 · 聚合 2048×50 ≈ 102 TB/s', '教学口径单 400 Gbps NIC'],
    ['跳3 存储落盘（共享瓶颈）', '5.67/2 ≈ 2.8 s', '全 fleet 共享 · 恒为 2 TB/s', '即 training 7.4 写盘下界'],
  ];
  rows.forEach(([a, b, c2, d], i) => {
    const y = 156 + i * 30;
    body.push(cap(36, y, a, { size: 9.5, weight: '650' }));
    body.push(cap(250, y, b, { mono: true, size: 9.5, color: i === 2 ? 'var(--seal-deep)' : undefined }));
    body.push(cap(400, y, c2, { size: 8.5 }));
    body.push(cap(36, y + 13, d, { size: 7.5 }));
  });

  // δ0 / δ1 spans
  body.push(`<path class="dia-edge strong" d="M 106 250 V 262 H 307 V 250" stroke="var(--seal)"/>`);
  body.push(cap(206, 278, 'δ0：GPU 可见停顿（staging D2H 段）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<path class="dia-edge strong" d="M 307 250 V 262 H 654 V 250"/>`);
  body.push(cap(480, 278, 'δ1：后台写盘，不占 GPU（upload 段）', { size: 9, anchor: 'middle' }));
  body.push(cap(36, 300, 'δ0 的 7 ms 是纯拷贝下界；training 7.4 取 δ0=0.3 s 含序列化/planner/集合 sync 开销（差约 40×）—— 优化空间在序列化与同步，不在 PCIe', { size: 9 }));

  const p1 = node({ id: 'p1', x: 36, y: 318, w: 316, h: 52, role: 'norm', title: '命题 1：稳态吞吐 ≤ min_i r_i', sub: '瓶颈跳 = 存储，比 D2H 聚合低约 400×', titleSize: 11.5, subSize: 8.5 });
  const p2 = node({ id: 'p2', x: 368, y: 318, w: 316, h: 52, role: 'attn', title: '异步 staging 把 GPU 从共享瓶颈解绑', sub: '只留在并行跳（D2H）上 · 扩存储压 δ1，扩 PCIe 无感', titleSize: 10.5, subSize: 8 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);
  body.push(edge(p1, p2, { nodes, pulse: true, dur: 1.3, delay: 1.5, uid: UID, eid: 'p' }));
  body.push(arrowHead(p2.left[0], p2.left[1], 1, 0));

  body.push(cap(36, 398, 'staging 容量账：每节点 8×0.35 = 2.8 GB pinned，双缓冲 5.6 GB —— 页锁定不可换出，须预留主机内存预算，否则 async_save 退化阻塞', { size: 9.5 }));
  body.push(cap(36, 416, 'NUMA 亲和：buffer 绑 GPU 本地 NUMA（single-numa-node）；跨 socket 取 min(64,40)=40 GB/s，只剩本地 62.5%（教学值）', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 434, '并发争用窗口 W = Σ_j B_j / BW_store：单作业 2.84 s 看似无压，J 份并发瓜分带宽 —— 可持续条件 W ≤ τ 与临界 J*≈27 见 §5 图', { size: 9.5 }));

  return scene(720, 450, body, { label: 'checkpoint 存储路径三跳：GPU HBM 每卡 0.35 GB 经 PCIe D2H 约 7 毫秒进 CPU pinned buffer，节点 2.8 GB 经 NIC 约 56 毫秒上传，全 fleet 5.7 TB 经共享存储 2 TB/s 约 2.8 秒落盘；δ0 是 GPU 可见停顿 δ1 后台写盘，瓶颈跳是存储比 D2H 聚合低 400 倍' }).svg();
}

/* ============================================================
 * 3.3 §5（afterHeading）— 并发争用窗口与可持续性：J*≈27.3
 * ============================================================ */
function ckptContentionWindow() {
  const UID = 'c3f';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '并发 I/O 争用窗口：单作业 73.2 GB/s ≪ 2 TB/s 毫无压力，压力来自并发 —— W ≤ τ 是异步是否还成立的硬约束', { size: 12, color: 'var(--ink-soft)' }));

  // W vs τ 轴（0..100 s → x 200..660）
  const AX = 200, AW = 460;
  body.push(cap(36, 66, 'W = Σ_j B_j / BW_store（式 7）', { mono: true, size: 9.5 }));
  body.push(cap(36, 82, 'τ = T* = 77.5 s（异步 δ0=0.3 s）', { mono: true, size: 9.5 }));
  const tauX = AX + (77.5 / 100) * AW;
  body.push(`<line class="dia-edge dash" x1="${tauX}" y1="90" x2="${tauX}" y2="248" stroke="var(--seal)"/>`);
  body.push(cap(tauX, 84, 'τ = 77.5 s', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  const rows = [
    ['J=1', 2.84, 'soft', 'W₁ = 2.84 s'],
    ['J=20', 56.7, 'soft', '56.7 s ≤ τ 可持续'],
    ['J=27', 76.7, 'warm', '76.7 s ≤ τ（临界内）'],
    ['J=28', 79.5, 'seal', '79.5 s > τ 发散'],
    ['J=30', 85.1, 'seal', '85.1 s > τ 发散'],
  ];
  rows.forEach(([lab, w, tone, note], i) => {
    const y = 96 + i * 30;
    body.push(cap(190, y + 15, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.4).toFixed(1)}" x="${AX}" y="${y}" width="${(w / 100 * AW).toFixed(1)}" height="20" rx="3"/>`);
    body.push(cap(AX + (w / 100 * AW) + 8, y + 15, note, { mono: true, size: 8.5, color: tone === 'seal' ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(36, 264, '命题 2（可持续性）：W ≤ τ ⇔ Σ_j B_j ≤ BW_store·τ —— 注入 > 服务则每轮净增、队列单调发散；W=τ 临界零余量，抖动会累积', { size: 9.5 }));
  body.push(cap(36, 282, 'J* = τ/W₁ = BW_store·τ/B = 77.5/2.84 ≈ 27.3 —— 27 份同规模作业可持续、28 份发散（每份有效带宽降到 BW_store/J）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  // 频率-容量耦合
  body.push(cap(36, 310, '频率-容量耦合（式 9）：BW_req = Σ_j B_j/T*_j —— 异步红利不是免费的，它把 GPU 停顿换成存储带宽需求', { size: 9.5 }));
  const c1 = node({ id: 'c1', x: 36, y: 326, w: 200, h: 48, role: 'data', title: '阻塞 δ0=2.8 s', sub: 'T*=236.6 s · 24.0 GB/s', mono: true, titleSize: 11, subSize: 8.5 });
  const c2 = node({ id: 'c2', x: 276, y: 326, w: 200, h: 48, role: 'attn', title: '异步 δ0=0.3 s', sub: 'T*=77.5 s · 73.2 GB/s（×3.06）', mono: true, titleSize: 11, subSize: 8 });
  const c3 = node({ id: 'c3', x: 516, y: 326, w: 168, h: 48, role: 'norm', title: '规模 8× 再叠加', sub: '207 GB/s（×2.83）· 合计 ×8.64', mono: true, titleSize: 10.5, subSize: 7.5 });
  nodes.push(c1, c2, c3); body.push(c1.svg, c2.svg, c3.svg);
  body.push(edge(c1, c2, { nodes, pulse: true, dur: 1.2, delay: 1.2, uid: UID, eid: 'f1' }));
  body.push(arrowHead(c2.left[0], c2.left[1], 1, 0));
  body.push(edge(c2, c3, { nodes, pulse: true, dur: 1.2, delay: 1.6, uid: UID, eid: 'f2' }));
  body.push(arrowHead(c3.left[0], c3.left[1], 1, 0));

  // 争用反馈链
  body.push(cap(36, 402, '争用反馈（把异步红利吃回去）：upload 延迟 → staging buffer 不释放 → 双缓冲耗尽 → async_save 阻塞等缓冲 → δ0 膨胀、停顿回归', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 420, '对策三条：① 错峰 stagger（峰值 7 TB/s 吸收突发，可持续 2 TB/s 是长期口径）② 存储 QoS per-job 配额 ③ 准入 Σ B_j/τ_j ≤ BW_store', { size: 9.5 }));
  body.push(cap(36, 438, '容量规划按 BW_req 预算存储而非单作业峰值 —— 否则作业数或规模一涨，存储先于 GPU 成为瓶颈', { size: 9.5 }));
  body.push(cap(36, 456, 'Tectonic 口径（herd [A]）：240 PB / 7500 SSD 服务器 / 可持续 2 TB/s / 峰值 7 TB/s；checkpoint 写入 highly bursty', { size: 9 }));

  return scene(720, 472, body, { label: '并发争用窗口：J 份作业一轮存档清空时间 W 等于总字节除以存储带宽，可持续当且仅当 W 小于等于存档间隔 τ；章脊临界 J 星约 27.3，27 份可持续 28 份发散；异步压 δ0 使带宽需求涨 3.06 倍，规模 8 倍再涨 2.83 倍，叠加 8.64 倍；争用反馈使异步退化阻塞' }).svg();
}

/* ============================================================
 * 3.3 §7（block 1）— 续训 K8S 编排：JobSet restart + checkpoint 加载
 * ============================================================ */
function ckptResumePipeline() {
  const UID = 'c3g';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, '续训编排：把 checkpoint 加载嵌进 JobSet 重启时间线 —— 编排只负责「把正确的存档按正确的网格搬到正确的节点」', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', 48, '故障发生', 'worker / 节点 / 维护驱逐', 'attn'],
    ['s1', 112, 'failurePolicy 匹配', 'onJobFailureReasons / podFailurePolicy · 五动作（3.1）', 'proj'],
    ['s2', 176, 'restartStrategy 执行', 'Recreate 删建 / BlockingRecreate 先全删 / InPlaceRestart 原地', 'op'],
    ['s3', 240, 'gang 调度（all-or-nothing）', '290 pods/s @15k 节点 · 2048 Pod 调度吞吐下界 ≈ 7 s', 'data'],
    ['s4', 304, '容器启动 → checkpoint 加载', '读 5.7 TB @2 TB/s ≈ 2.8 s 下界 + H2D + 按新网格 resharding', 'cache'],
    ['s5', 368, 'rendezvous / NCCL 重建 → 续训', '全局游标不动 · 优化器热免 warmup（recap training 7.4）', 'norm'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 380, h: 44, role, title, sub, titleSize: 11, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 5; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].bottom, portTo: steps[i + 1].top, pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(steps[i + 1].top[0], steps[i + 1].top[1], 0, 1));
  }

  // 右侧：restartStrategy × 存档位置矩阵要点
  body.push(zone({ x: 440, y: 48, w: 244, h: 240, label: 'restartStrategy × 存档位置' }));
  body.push(cap(456, 84, 'InPlaceRestart + 本地存档', { size: 9.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(456, 100, '= 恢复最快（节点不变，无 fabric 读）', { size: 8.5 }));
  body.push(cap(456, 116, '只适用「进程挂、节点健康」（hang/app）', { size: 8 }));
  body.push(cap(456, 140, '节点级硬件故障必须 Recreate 换节点', { size: 8.5 }));
  body.push(cap(456, 156, '本地存档随旧节点丢失 → 靠共享存储', { size: 8.5 }));
  body.push(cap(456, 172, '或 clique 复制（find_latest/load 取回）', { size: 8.5 }));
  body.push(cap(456, 196, '存档位置的选择必须和 restartStrategy', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(456, 212, '的故障域假设匹配（§3.2 权衡的落点）', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(456, 240, 'InPlaceRestart 需同名 feature gate', { size: 8 }));
  body.push(cap(456, 256, '（alpha 默认关，3.1 §5）', { size: 8 }));
  body.push(cap(456, 276, 'NVRx InJob restart（ft_launcher）', { size: 8 }));

  body.push(cap(440, 316, '加载侧读放大削减（MegaScale）：', { size: 9 }));
  body.push(cap(440, 332, '同一 DP group 共享 partition，', { size: 8.5 }));
  body.push(cap(440, 348, '单 worker 读 HDFS 再广播给组内', { size: 8.5 }));
  body.push(cap(440, 364, 'DP=128 → 存储读负载降到 1/128', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(440, 388, 'H2D 与 D2H 对称：每卡 0.35 GB', { size: 8.5 }));
  body.push(cap(440, 404, '约 5–7 ms（PCIe Gen5 64 GB/s）', { size: 8.5 }));

  body.push(cap(36, 432, '对象存储陷阱：读-after-write 一致性视实现 —— 恢复读档须确认存档已可见再加载；LIST/HEAD 有速率限制，批量确认勿逐 part 轮询', { size: 9.5 }));
  body.push(cap(36, 450, '续训语义（五分量/全局游标/优化器热态）recap training 7.4 §1/§5；弹性伸缩（成员变化→新网格加载）的编排接口归 3.2', { size: 9.5, color: 'var(--seal-deep)' }));

  return scene(720, 466, body, { label: '续训编排流水线：故障发生后 JobSet failurePolicy 匹配五动作，restartStrategy 三档执行重建，gang 调度按 290 pods 每秒吞吐下界 2048 Pod 约 7 秒，容器启动后从存储读 5.7 TB 约 2.8 秒加 H2D 与 resharding，rendezvous 重建后续训；InPlaceRestart 加本地存档最快但只适用节点健康故障' }).svg();
}

/* ============================================================
 * 3.4 §4（block 0）— NVSentinel：GPU 故障到编排动作全链
 * ============================================================ */
function nvSentinelPipeline() {
  const UID = 'c3h';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'NVSentinel v1.33.0 全链：信号 → 决策 → 执行 → 回服务，without human intervention（GPU 专用整链）', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', 48, 'health monitors（GPU/syslog/CSP/K8s-object）', 'GPU monitor 经 DCGM poll 默认 15 s · fatal = action ≠ NONE', 'attn'],
    ['s1', 118, 'platform connectors', '验证 + 持久化 + 更新 node condition（gRPC）', 'proj'],
    ['s2', 188, 'fault quarantine', 'CEL 规则判 cordon + 熔断防大规模误隔离', 'op'],
    ['s3', 258, 'node drainer', '按 namespace 驱逐：immediate / allow-completion / delete-after-timeout', 'data'],
    ['s4', 328, 'fault remediation', 'drain 后建 maintenance CR：GPUReset（秒级）或 reboot（分钟级）', 'cache'],
    ['s5', 398, '回服务（uncordon）', '节点重新可调度 · 收诊断日志', 'norm'],
  ].map(([id, y, title, sub, role]) => {
    const n = node({ id, x: 36, y, w: 380, h: 44, role, title, sub, titleSize: 10.5, subSize: 7.5 });
    nodes.push(n); body.push(n.svg);
    return n;
  });
  for (let i = 0; i < 5; i++) {
    body.push(edge(steps[i], steps[i + 1], { nodes, portFrom: steps[i].bottom, portTo: steps[i + 1].top, pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `c${i}` }));
    body.push(arrowHead(steps[i + 1].top[0], steps[i + 1].top[1], 0, 1));
  }

  // 右侧注记
  body.push(cap(440, 70, 'health watches：Memory ECC / Thermal /', { size: 8.5 }));
  body.push(cap(440, 86, 'PCIe replay / Power / InfoROM / NVLink', { size: 8.5 }));
  body.push(cap(440, 102, '接 gpu 11.3 XID 154 五档 recovery action', { size: 8.5 }));
  body.push(cap(440, 140, 'incident suppression 抑制重复事件', { size: 8.5 }));
  body.push(cap(440, 156, 'probe watchdog 兜底 DCGM 自身卡死', { size: 8.5 }));
  body.push(zone({ x: 440, y: 176, w: 244, h: 74, tone: 'seal', label: '熔断（安全阀）' }));
  body.push(cap(456, 210, '5 分钟窗口内 cordon 节点数达总数', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(456, 226, '50% 即跳闸 → 暂停所有事件处理', { size: 8.5, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(456, 242, '大比例同报更可能是监控侧故障', { size: 8 }));
  body.push(cap(440, 274, '训练 ns 配 allow-completion：给 checkpoint', { size: 8.5 }));
  body.push(cap(440, 290, '留窗口（触发 ckpt → 等 upload → drain）', { size: 8.5 }));
  body.push(cap(440, 328, 'reset 单卡粒度秒级，其余卡继续服务；', { size: 8.5 }));
  body.push(cap(440, 344, 'reset 失败/节点级故障才升级 reboot', { size: 8.5 }));
  body.push(cap(440, 382, 'Preflight（可选）：mutating webhook 注入', { size: 8.5 }));
  body.push(cap(440, 398, '诊断 init container，坏卡在准入就被拦下', { size: 8.5 }));

  body.push(cap(36, 462, '部署：需 GPU Operator dcgm.enabled=true（直连 DCGM standalone，而非 dcgm-exporter）+ cert-manager', { size: 9.5 }));
  body.push(cap(36, 480, '默认仅 health monitoring —— quarantine/drainer/remediation 经 Helm 渐进开启；NVIDIA 内部部署默认开 full remediation', { size: 9.5 }));
  body.push(cap(36, 498, '最大部署 >1,100 节点 / 约 40,000 GPU，每月处理数千万健康事件（约合百万级/日）—— 靠人读 dmesg 再敲 kubectl 不可能', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 516, 'NPD 只报不治（Event/NodeCondition），通用治理靠 Descheduler / mediK8S NHC+Poison-Pill / Cluster API MHC；NVSentinel 是 GPU 特化一条龙', { size: 9 }));

  return scene(720, 532, body, { label: 'NVSentinel 故障检测恢复流水线：health monitors 经 DCGM 15 秒 poll 采集，fatal 判据为推荐动作非 NONE，platform connectors 验证持久化，fault quarantine 用 CEL 规则 cordon 并有 5 分钟窗口 50% 熔断，node drainer 按 namespace 三模式驱逐，remediation 建 maintenance CR 做秒级 GPUReset 或分钟级 reboot，最后 uncordon 回服务' }).svg();
}

/* ============================================================
 * 3.4 §7（afterHeading）— 恢复总时间 R 六环分解：R 主导故障损失
 * ============================================================ */
function recoverySixRings() {
  const UID = 'c3i';
  const body = [];
  const nodes = [];

  body.push(cap(36, 24, 'R 六环分解（式 2）：平台可观测、可压缩 —— 章脊教学 R = 295 s ≈ 4.9 min', { size: 12, color: 'var(--ink-soft)' }));

  const rings = [
    ['r0', 'detect', '15 s', 'DCGM poll 15s · preflight 前移', 'attn'],
    ['r1', 'locate', '30 s', 'flight recorder + XID 154', 'proj'],
    ['r2', 'isolate', '60 s', 'cordon CEL + drain 模式', 'op'],
    ['r3', 'replace', '120 s', 'hot spare · 2048 Pod≈7 s', 'data'],
    ['r4', 'reload', '10 s', '读档 2.8 s + H2D + reshard', 'cache'],
    ['r5', 'rebuild', '60 s', 'rendezvous + NCCL 重建', 'norm'],
  ].map(([id, title, sub, note, role], i) => {
    const n = node({ id, x: 36 + i * 110, y: 48, w: 100, h: 56, role, title, sub, mono: true, titleSize: 11, subSize: 9 });
    nodes.push(n); body.push(n.svg);
    body.push(cap(36 + i * 110 + 50, 122, note.split(' · ')[0], { size: 7, anchor: 'middle' }));
    return n;
  });
  for (let i = 0; i < 5; i++) {
    body.push(edge(rings[i], rings[i + 1], { nodes, pulse: true, dur: 0.9, delay: i * 0.3, uid: UID, eid: `r${i}` }));
    body.push(arrowHead(rings[i + 1].left[0], rings[i + 1].left[1], 1, 0));
  }

  // R 账条（295 s → 620 px，unit 2.1）
  body.push(cap(36, 152, 'R = 15+30+60+120+10+60 = 295 s（XID fatal + allow-completion drain + hot spare 口径）', { mono: true, size: 10, weight: '650' }));
  body.push(bars({ x: 36, y: 160, h: 20, unit: 2.1, segs: [{ w: 15, tone: 'seal' }, { w: 30, tone: 'soft' }, { w: 60, tone: 'soft' }, { w: 120, tone: 'warm' }, { w: 10, tone: 'soft' }, { w: 60, tone: 'ink' }] }));
  body.push(cap(36, 198, 'replace 120 s 是最大环（hot spare 调度+容器启动）；detect 环 straggler/SDC 走统计窗口更长，须单独估', { size: 8.5 }));

  // R 主导账
  const p1 = node({ id: 'p1', x: 36, y: 218, w: 316, h: 56, role: 'attn', title: 'R/MTBF = 295/10⁴ = 2.95%', sub: '丢失工作 (T*/2)/MTBF = 38.7/10⁴ = 0.39%', mono: true, titleSize: 12, subSize: 8.5 });
  const p2 = node({ id: 'p2', x: 368, y: 218, w: 316, h: 56, role: 'norm', title: '比值 2R/T* ≈ 7.6 → R 主导', sub: '编排主攻方向是压 R，不是压 T（T* 不变）', titleSize: 11.5, subSize: 8.5 });
  nodes.push(p1, p2); body.push(p1.svg, p2.svg);
  body.push(edge(p1, p2, { nodes, pulse: true, strong: true, dur: 1.3, delay: 1.6, uid: UID, eid: 'p' }));
  body.push(arrowHead(p2.left[0], p2.left[1], 1, 0));
  body.push(cap(36, 296, 'InPlaceRestart + 本地存档把 R 压到 60 s（节点健康故障，跳过 replace + fabric reload）→ R 项 0.60%、比值 1.55，主导性大幅削弱', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 322, '实测锚：MegaScale 检测+诊断 <10 min、追平 <15 min（含 T/2 重算，非纯 R，不可直接比大小）', { size: 9.5 }));
  body.push(cap(36, 340, 'Unicron 人工 68 min = 30 hang 检测 + 9 resubmit + 14 env/CUDA 重建 + 15 recompute（丢失工作，另计）', { size: 9.5 }));
  body.push(cap(36, 358, 'Llama3 自动化率 (466−3)/466 ≈ 99.4%；goodput G = 时间占比（>90%）≠ MFU = 算力利用率（55.2%），两维度不可混', { size: 9.5 }));
  body.push(cap(36, 376, '备机池账（§5）：E[n_occ] = Λ·T_repair 期望线性，SLO 分位数含 z√Λ 余量 —— Λ=1/h、T_repair=4h 备 6 台仍 11.1% 不够、备 10 台 0.28%', { size: 9 }));

  return scene(720, 392, body, { label: 'R 六环分解：检测 15 秒定位 30 秒隔离 60 秒替换 120 秒重载 10 秒重建 60 秒共 295 秒；R 除 MTBF 得 2.95% 对丢失工作 0.39%，比值 7.6 说明 R 主导故障损失，压 R 优于压 T；InPlaceRestart 加本地存档可把 R 压到 60 秒' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    replacesBlock: 0,
    title: 'v2 五层编译链：TrainJob→Runtime→JobSet→Job→Pod（PET_* 注入 16 rank）',
    svg: trainJobCompileChain,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    afterHeading: /^## 6\. /,
    title: 'failurePolicy 预算传播：事件流存活 9 对 4（六 alpha gate 默认关）',
    svg: failurePolicyBudget,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    replacesBlock: 0,
    title: 'torch elastic 三层结构：job manager / agent / rendezvous（c10d 推荐）',
    svg: elasticThreeLayer,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    afterHeading: /^## 4\. /,
    title: '弹性 rendezvous 重建账：48.6 s vs 113.6 s（时间界 ≥65 s，预知先存档 G=98.65%）',
    svg: rendezvousRebuildAccount,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    replacesBlock: 0,
    title: 'checkpoint 存储路径逐跳：D2H 7 ms / NIC 56 ms / 存储 2.8 s（瓶颈跳）',
    svg: ckptStoragePath,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    afterHeading: /^## 5\. /,
    title: '并发争用窗口：W ≤ τ 可持续，J*≈27.3（27 可持续 28 发散）',
    svg: ckptContentionWindow,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    replacesBlock: 1,
    title: '续训编排流水线：failurePolicy→restartStrategy→gang→读档→续训',
    svg: ckptResumePipeline,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    replacesBlock: 0,
    title: 'NVSentinel 全链：DCGM→cordon CEL（熔断 5min/50%）→drain→GPUReset→回服务',
    svg: nvSentinelPipeline,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    afterHeading: /^## 7\. /,
    title: 'R 六环分解 295 s：R 主导故障损失（2.95% vs 0.39%，比值 7.6）',
    svg: recoverySixRings,
  },
];
