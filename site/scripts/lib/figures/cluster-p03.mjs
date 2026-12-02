// cluster P3（03-training-orchestration）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + feDropShadow 软阴影 +
// 左名/右指标双栏扫读 + 暖→冷 ramp + 朱砂强调代价 + sig-bar 生长条 + 缓动脉冲 + 设计化 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar/sig-cell --i ≤ 2.6。
// census：3.1 block0 五层编译链 / §4 重试代价 / §5 五动作与三档时序 / §6 预算事件流 / §7 gang 注入；
//         3.2 block0 三层执行结构 / §4 重建时间 / §5 四条路径 / §6 三个数与 break-even；
//         3.3 block0 存储路径逐跳 / §2 字节与间隔 / §5 争用窗口 / §6 存储拓扑 / block1 续训流水线；
//         3.4 block0 NVSentinel 全链 / §5 备机池 / §7 R 六环 / §8 自动对人工。
//         （3.1 block1 事件序 / 3.2 block1 TODO / block2 四步规程 = 伪代码豁免，管线走纸面算法面板）

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权（沿 cluster-p01 先例）。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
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

// 双栏扫读文本：左名/左注 + 右指标/右注
const dual = (x, y, w, name, sub, metric, msub, { hot = false, tsize = 12.5, msize = 11.5 } = {}) =>
  `<text class="dia-title" x="${x + 16}" y="${y + 21}" font-size="${tsize}">${name}</text>` +
  (sub ? `<text class="dia-sub" x="${x + 16}" y="${y + 39}" font-size="9">${sub}</text>` : '') +
  (metric ? `<text class="dia-mono" x="${x + w - 16}" y="${y + 21}" text-anchor="end" font-size="${msize}" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>` : '') +
  (msub ? `<text class="dia-sub" x="${x + w - 16}" y="${y + 39}" text-anchor="end" font-size="8.5">${msub}</text>` : '');

// 设计化 callout：朱砂洗底 = 代价/陷阱，纸面凹底 = 公式/结论
const sealBox = (x, y, w, h, lines, { size = 9.5 } = {}) => {
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size, color: 'var(--seal-deep)' })));
  return out.join('');
};
const sunkBox = (x, y, w, h, text, { size = 10, mono = true } = {}) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size, mono, weight: '650' });

// 显式箭头三角（kit 的 marker-end 被 CSS 关闭）
const arrowHead = (x, y, dx, dy) => {
  const len = Math.hypot(dx, dy) || 1;
  const ux = dx / len, uy = dy / len, px = -uy, py = ux;
  const bx = x - 7 * ux, by = y - 7 * uy;
  return `<path d="M${x} ${y} L${(bx + 3.5 * px).toFixed(1)} ${(by + 3.5 * py).toFixed(1)} L${(bx - 3.5 * px).toFixed(1)} ${(by - 3.5 * py).toFixed(1)} Z" fill="rgb(24 27 32 / 0.45)"/>`;
};

/* ============================================================
 * 3.1 §2（block 0）— v2 五层编译链：一份 yaml 怎么变成 16 个进程
 * ============================================================ */
function trainJobCompileChain() {
  const UID = 'c3a';
  const body = [];
  body.push(gradDefs(UID, [['user', '#f7edde', '#f0e1c8'], ['tmpl', '#f4f0e3', '#ece4d0'], ['js', '#eef1f4', '#e2e7ec'], ['job', '#e9edf2', '#d9e1ea'], ['pod', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '一份 yaml 怎么变成 16 个进程：五层编译链，每层只翻译自己那一段', { size: 12.5, color: 'var(--ink-soft)' }));

  const steps = [
    ['user', 'TrainJob', '用户提交的期望状态 · numNodes=2', '1 份声明', 'namespace 级'],
    ['tmpl', 'ClusterTrainingRuntime', '集群级模板 · mlPolicy.torch', '平台维护', '跨 namespace 复用'],
    ['js', 'JobSet', '作业原语 · replicatedJobs[node]', 'replicas=2', 'failurePolicy 在这层'],
    ['job', 'Job ×2', 'Indexed · 每 Job 1 Pod · 自动建 DNS', '2 个子 Job', 'headless Service'],
    ['pod', 'Pod ×2', '形态 P1：每 Pod 8 GPU · 调度器绑卡', '16 rank', '容器内 torchrun'],
  ];
  steps.forEach(([g, name, sub, metric, msub], i) => {
    const y = 48 + i * 64;
    body.push(gradCard(UID, g, 36, y, 372, 50, i === 4 ? '#a9bfa9' : '#c6c0af'));
    body.push(dual(36, y, 372, name, sub, metric, msub, { tsize: i === 1 ? 11.5 : 12.5, hot: i === 4 }));
    if (i < 4) {
      const d = `M 222 ${y + 50} V ${y + 64}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.35, 1.0));
      body.push(arrowHead(222, y + 64, 0, 1));
    }
  });

  // 右栏三张注记卡
  body.push(gradCard(UID, 'note', 436, 48, 248, 92, '#cbb98d'));
  body.push(cap(452, 70, '谁在推动这条链', { size: 11, weight: '650' }));
  body.push(cap(452, 88, '控制器反复比对期望与实际状态', { size: 9 }));
  body.push(cap(452, 104, 'numNodes 2→3：下一轮补建一个 Job', { size: 9 }));
  body.push(cap(452, 120, '漏掉一次事件不丢状态（level-triggered）', { size: 9 }));

  body.push(gradCard(UID, 'note', 436, 152, 248, 118, '#cbb98d'));
  body.push(cap(452, 174, '进程怎么找到彼此', { size: 11, weight: '650' }));
  const pets = [['PET_NNODES=2', 'PET_NODE_RANK'], ['PET_NPROC_PER_NODE=8', ''], ['PET_MASTER_ADDR', 'PET_MASTER_PORT']];
  pets.forEach((row, r) => {
    row.forEach((t, c) => {
      if (!t) return;
      const x = 452 + c * 112, y = 184 + r * 18;
      body.push(`<rect x="${x}" y="${y}" width="${c === 0 && r === 1 ? 208 : 104}" height="14" rx="4" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
      body.push(cap(x + 6, y + 10.5, t, { mono: true, size: 7.5 }));
    });
  });
  body.push(cap(452, 250, 'torchrun 读 PET_* 完成静态 rendezvous', { size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(452, 264, '8 进程 × 2 节点 = 16 rank', { mono: true, size: 9 }));

  body.push(gradCard(UID, 'note', 436, 282, 248, 72, '#cbb98d'));
  body.push(cap(452, 304, 'v1 走另一条链', { size: 11, weight: '650' }));
  body.push(cap(452, 322, 'PyTorchJob 不经 JobSet，直接建 Pod', { size: 9 }));
  body.push(cap(452, 338, '注入 MASTER_ADDR / WORLD_SIZE / RANK', { mono: true, size: 8 }));

  body.push(cap(36, 384, '两条链在 Pod 跑起来之后等价，差别全在失败语义（§5）与弹性接口（3.2：v2 尚不支持）', { size: 9.5 }));
  body.push(sealBox(36, 396, 648, 26, ['内置 *-distributed 模板五个：torch / deepspeed / jax / mlx / xgboost（v2.4.0）'], { size: 9.5 }));
  body.push(cap(36, 442, '仓库已改名：kubeflow/training-operator 301 → kubeflow/trainer，引用旧仓库名的材料须按新 org 校正', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 458, body, { label: 'v2 五层编译链：TrainJob 经 runtimeRef 指向 ClusterTrainingRuntime 模板，控制器比对期望与实际状态编译成 JobSet，replicatedJobs 展开两个 Indexed Job 各一个 Pod，注入 PET 五个环境变量后 torchrun 拉起 8 进程乘 2 节点共 16 rank；v1 PyTorchJob 直接建 Pod 对照' }).svg();
}

/* ============================================================
 * 3.1 §4（afterHeading）— 重试额度值多少 GPU 时间：三档策略
 * ============================================================ */
function retryCostBudget() {
  const UID = 'c3j';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['soft', '#f3f1ea', '#e8e5dc'], ['seal', '#c4503f', '#a83228'], ['bw', '#e8c9a8', '#d9b48c'], ['bc', '#c9d2de', '#aebcd2'], ['bs', '#d8d5cc', '#c9c4b8']]));

  body.push(cap(36, 28, '重试额度 b=3 值多少 GPU 时间：三档策略的期望失败尝试数与白烧', { size: 12.5, color: 'var(--ink-soft)' }));

  // 两档链继续条件对比
  body.push(gradCard(UID, 'warm', 36, 48, 316, 104, '#cbb98d'));
  body.push(cap(52, 70, 'OnFailure：失败就重试', { size: 11, weight: '650' }));
  body.push(cap(52, 88, '链继续条件 = 失败（p_fail = 0.5）', { size: 9 }));
  body.push(cap(52, 108, 'E[F] = 0.5 + 0.25 + 0.125 + 0.0625', { mono: true, size: 9.5 }));
  body.push(cap(52, 132, '期望失败 0.9375 次', { mono: true, size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(336, 132, '最多 b+1 = 4 次尝试', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'cool', 368, 48, 316, 104, '#aebcd2'));
  body.push(cap(384, 70, 'ExitCode：只有可重试错误才继续', { size: 11, weight: '650' }));
  body.push(cap(384, 88, '链继续条件 = 失败且可重试 q = 0.5×0.7 = 0.35', { size: 9 }));
  body.push(cap(384, 108, 'E[F] = 0.5 × (1 − 0.35⁴) / 0.65', { mono: true, size: 9.5 }));
  body.push(cap(384, 132, '期望失败 0.7577 次', { mono: true, size: 11, weight: '650', color: 'var(--ink-soft)' }));
  body.push(cap(668, 132, '退出码 1-127 永久 / 128-255 可重试', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));

  // 白烧对比条
  body.push(cap(36, 178, '白烧的 GPU 时间 W = E[F] × n × t_fail（n=16、t_fail=600 s，教学假设）', { size: 10 }));
  body.push(cap(684, 178, '作业最终成功概率', { size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  const rows = [
    ['OnFailure', 9000, '2.50 GPU·h', '0.9375', 'bw', false],
    ['ExitCode', 7273.8, '2.02 GPU·h', '0.7577', 'bc', false],
    ['Never', 4800, '1.33 GPU·h', '0.5', 'bs', true],
  ];
  rows.forEach(([name, w, gh, succ, g, last], i) => {
    const y = 190 + i * 26;
    body.push(cap(150, y + 14, name, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${(w / 9000 * 300).toFixed(1)}" height="18" rx="4" fill="url(#${UID}-${g})"/>`);
    body.push(cap(160 + w / 9000 * 300 + 8, y + 13, `${w} GPU·s`, { mono: true, size: 9.5, weight: '650' }));
    body.push(cap(560, y + 13, gh, { mono: true, size: 8.5, color: 'var(--ink-faint)' }));
    body.push(cap(684, y + 13, succ, { mono: true, size: 9.5, anchor: 'end', color: last ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(sealBox(36, 276, 648, 42, [
    '省 9000 − 7273.8 = 1726.2 GPU·s（约 28.8 GPU·min）= 不再对永久错误无谓重试',
    '代价：成功率 0.9375 → 0.7577，永久错误直接终止作业 → 只适合「失败分类可信 + 有自动重提交」的平台',
  ]));
  body.push(sunkBox(36, 330, 648, 26, 'ExitCode 终态守恒：成功 0.7577 + 永久终止 0.2273 + 重试耗尽 0.0150 = 1.0000'));
  body.push(cap(36, 378, 'Never 档不重试：E[F] = p_fail = 0.5，白烧 4800 GPU·s，但一次瞬时抢占就把整个作业打死', { size: 9.5 }));
  body.push(cap(36, 396, 'b 是次数上限不是时间上限：重试之间的 backoff 等待计入 R（training 7.4），不进 t_fail', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 412, body, { label: '重试代价三档对比：OnFailure 链继续条件是失败概率 0.5，期望失败 0.9375 次白烧 9000 GPU 秒；ExitCode 链继续条件是失败且可重试 q 等于 0.35，期望失败 0.7577 次白烧 7273.8；Never 不重试期望 0.5 白烧 4800；省 1726.2 GPU 秒的代价是成功率下降' }).svg();
}

/* ============================================================
 * 3.1 §5（afterHeading）— JobSet 五动作 × 三档重建时序 × 联动链
 * ============================================================ */
function jobsetPrimitives() {
  const UID = 'c3k';
  const body = [];
  body.push(gradDefs(UID, [['row', '#fbf7ef', '#f4ecdd'], ['alt', '#f3f1ea', '#e8e5dc'], ['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '一次失败重建多少：五个动作按「重建范围 × 是否计预算」分档', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(52, 46, '动作（rules 按序匹配、首条命中执行）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(330, 46, '重建范围', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(452, 46, '重试预算', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(556, 46, 'feature gate', { size: 8.5, color: 'var(--ink-faint)' }));

  const acts = [
    ['FailJobSet', '不重建，终态 Failed', '—', '默认可用', false],
    ['RestartJobSet', '全部子 Job', '计预算', '默认可用', false],
    ['RestartJobSetAndIgnoreMaxRestarts', '全部子 Job', '不计预算', '默认可用', true],
    ['RestartJob', '仅失败的那一个子 Job', '计预算', 'alpha 默认关', false],
    ['RestartJobAndIgnoreMaxRestarts', '仅失败的那一个子 Job', '不计预算', 'alpha 默认关', true],
  ];
  acts.forEach(([name, scope, budget, gate, free], i) => {
    const y = 54 + i * 32;
    body.push(gradCard(UID, i % 2 ? 'alt' : 'row', 36, y, 648, 28, free ? '#a9bfa9' : '#c6c0af', 6));
    body.push(cap(52, y + 18, name, { mono: true, size: name.length > 28 ? 8 : 9 }));
    body.push(cap(330, y + 18, scope, { size: 9 }));
    body.push(cap(452, y + 18, budget, { size: 9, weight: '650', color: free ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
    body.push(cap(556, y + 18, gate, { size: 9, color: gate.startsWith('alpha') ? 'var(--seal-deep)' : 'var(--ink-faint)' }));
  });

  body.push(cap(36, 238, '重建时序三档：写在 failurePolicy.restartStrategy，JobSet 没有顶层 restartPolicy', { size: 10.5, color: 'var(--ink-soft)' }));
  const modes = [
    ['Recreate（默认）', '逐个删建', '旧 Pod 与新 Pod 可能短暂共存', 'cool'],
    ['BlockingRecreate', '先全删再建', '旧一代删干净才建新一代，不抢资源', 'cool'],
    ['InPlaceRestart', '健康 Pod 原地重启', '只重启容器进程，省掉 Pod 生命周期段', 'ok'],
  ];
  modes.forEach(([name, how, note, g], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 250, 200, 96, i === 2 ? '#a9bfa9' : '#aebcd2'));
    body.push(cap(x + 14, 272, name, { size: 10.5, weight: '650' }));
    body.push(cap(x + 14, 290, how, { size: 9.5, color: 'var(--seal-deep)' }));
    // 时序小图：旧代/新代两条
    const oldW = i === 0 ? 60 : i === 1 ? 46 : 156;
    const newX = i === 0 ? x + 60 : i === 1 ? x + 66 : x + 14;
    body.push(`<rect x="${x + 14}" y="300" width="${oldW}" height="9" rx="3" fill="#c9c4b8"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.2).toFixed(2)}" x="${newX}" y="313" width="${i === 2 ? 60 : 100}" height="9" rx="3" fill="url(#${UID}-seal)" opacity="0.75"/>`);
    body.push(cap(x + 14, 334, note, { size: 8 }));
  });
  body.push(cap(36, 362, '灰条 = 旧一代 Pod，朱砂条 = 新一代；InPlaceRestart 的灰条不删（健康 Pod 保留），只重启失败 Pod 的容器', { size: 8.5, color: 'var(--ink-faint)' }));

  // 联动链
  body.push(cap(36, 390, '与 K8S podFailurePolicy 联动：计划内维护驱逐不消耗重试预算', { size: 10.5, color: 'var(--ink-soft)' }));
  const chain = ['计划内维护驱逐', 'Pod 打上 DisruptionTarget', '子 Job podFailurePolicy 命中', '重启但不计预算'];
  chain.forEach((t, i) => {
    const x = 36 + i * 166;
    body.push(gradCard(UID, i === 3 ? 'ok' : 'row', x, 402, 150, 34, i === 3 ? '#a9bfa9' : '#cbb98d', 8));
    body.push(cap(x + 75, 423, t, { size: i === 1 ? 8 : 9, anchor: 'middle', weight: i === 3 ? '650' : undefined, color: i === 3 ? 'var(--ink-soft)' : undefined }));
    if (i < 3) {
      body.push(edge([x + 150, 419], [x + 166, 419], { pulse: true, dur: 1.0, delay: i * 0.4, uid: UID, eid: `l${i}` }));
      body.push(arrowHead(x + 166, 419, 1, 0));
    }
  });
  body.push(cap(36, 456, 'JobSet 规则命中 onJobFailureReasons: [PodFailurePolicy] → RestartJobSetAndIgnoreMaxRestarts（官方 host-maintenance 例）', { size: 9 }));
  body.push(sealBox(36, 468, 648, 42, [
    '六个 alpha gate 全部默认关：InPlaceRestart / RestartJob / ElasticJobSet / ExecutionAttemptsTracking /',
    'JobSetActiveDeadlineSeconds / JobSetWorkloadAwareSchedulingAPI（TLSOptions 是 GA 锁 true，不属 alpha）',
  ], { size: 9 }));
  body.push(cap(36, 530, '无命中规则时默认动作 = RestartJobSet（计预算）；用任何 alpha 原语前先确认 gate 已开', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 546, body, { label: 'JobSet failurePolicy 五动作按重建范围与是否计预算分档，RestartJob 系受 alpha gate 默认关；restartStrategy 三档 Recreate 逐个删建、BlockingRecreate 先全删再建、InPlaceRestart 健康 Pod 原地重启；维护驱逐经 DisruptionTarget 与 podFailurePolicy 联动走不计预算重启' }).svg();
}

/* ============================================================
 * 3.1 §6（afterHeading）— 预算传播：同一条事件流活 9 个还是 4 个
 * ============================================================ */
function failurePolicyBudget() {
  const UID = 'c3b';
  const body = [];
  const EV = 'M M F M F M F M F M F M M M M'.split(' ');
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['m', '#eef1f4', '#e2e7ec'], ['f', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['note', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '把计划内中断摘出重试预算：同一条事件流，作业活到第 9 个还是第 4 个', { size: 12.5, color: 'var(--ink-soft)' }));
  // 图例
  body.push(`<rect x="36" y="40" width="14" height="14" rx="4" fill="url(#${UID}-m)" stroke="#aebcd2"/>`);
  body.push(cap(56, 51, 'M = 维护驱逐（计划内）', { size: 9 }));
  body.push(`<rect x="210" y="40" width="14" height="14" rx="4" fill="url(#${UID}-f)" stroke="#cbb98d"/>`);
  body.push(cap(230, 51, 'F = 普通故障（意外）', { size: 9 }));
  body.push(cap(390, 51, '预算上限 b=3，判据 c≥b → 终态 Failed', { size: 9, color: 'var(--seal-deep)' }));

  // 有联动 lane
  body.push(gradCard(UID, 'ok', 36, 64, 648, 116, '#a9bfa9'));
  body.push(cap(52, 84, '有 podFailurePolicy 联动：只有 F 计预算，M 免费重启', { size: 10.5, weight: '650' }));
  EV.forEach((e, i) => {
    const x = 52 + i * 41;
    const failed = i === 8;
    body.push(`<g class="sig-cell" style="--i:${(i * 0.12).toFixed(2)}"><rect x="${x}" y="96" width="36" height="26" rx="6" fill="url(#${UID}-${e === 'F' ? 'f' : 'm'})" stroke="${failed ? 'var(--seal)' : e === 'F' ? '#cbb98d' : '#aebcd2'}" stroke-width="${failed ? 1.8 : 1}"/>` +
      `<text class="dia-sub dia-mono" x="${x + 18}" y="113" text-anchor="middle" font-size="9.5"${failed ? ' style="fill:var(--seal-deep)" font-weight="700"' : ''}>${e}</text></g>`);
    body.push(cap(x + 18, 134, String(i + 1), { mono: true, size: 7, anchor: 'middle', color: 'var(--ink-faint)' }));
    if (e === 'F' && i <= 8) body.push(cap(x + 18, 148, i === 8 ? 'c≥3 终态' : `计数 c=${i === 2 ? 1 : i === 4 ? 2 : 3}`, { mono: true, size: 7.5, anchor: 'middle', color: i === 8 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(52, 168, '第 3/5/7 个事件各重启一次；第 9 个事件（第 4 次 F）命中 c≥3 → Failed；已发生的 5 次 M 全部免费重启', { size: 8.5 }));

  // 无联动 lane
  body.push(gradCard(UID, 'bad', 36, 192, 648, 104, '#cf9d92'));
  body.push(cap(52, 212, '无联动：M 也计预算', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  EV.forEach((e, i) => {
    const x = 52 + i * 41;
    const dead = i >= 4, failed = i === 3;
    if (dead) {
      body.push(`<rect class="dia-mx-off" x="${x}" y="224" width="36" height="26" rx="6"/>`);
      body.push(cap(x + 18, 241, e, { mono: true, size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    } else {
      body.push(`<g><rect x="${x}" y="224" width="36" height="26" rx="6" fill="url(#${UID}-${e === 'F' ? 'f' : 'm'})" stroke="${failed ? 'var(--seal)' : e === 'F' ? '#cbb98d' : '#aebcd2'}" stroke-width="${failed ? 1.8 : 1}"/>` +
        `<text class="dia-sub dia-mono" x="${x + 18}" y="241" text-anchor="middle" font-size="9.5"${failed ? ' style="fill:var(--seal-deep)" font-weight="700"' : ''}>${e}</text></g>`);
      body.push(cap(x + 18, 264, failed ? 'c≥3 终态' : `计数 c=${i + 1}`, { mono: true, size: 7.5, anchor: 'middle', color: failed ? 'var(--seal-deep)' : undefined }));
    }
    body.push(cap(x + 18, 276, String(i + 1), { mono: true, size: 7, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(216, 264, '第 4 个事件（一次 M）就命中 c≥3 → Failed，余下 7 次 M 与 4 次 F 没机会发生', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(sunkBox(36, 308, 648, 26, '存活事件数 9 对 4（比值 2.25）：把计划内中断摘出去 = 预算全留给真正的意外故障'));

  const a1 = { id: 'a1', x: 36, y: 348, w: 316, h: 60 };
  const a2 = { id: 'a2', x: 368, y: 348, w: 316, h: 60 };
  body.push(gradCard(UID, 'note', a1.x, a1.y, a1.w, a1.h, '#cbb98d'));
  body.push(dual(a1.x, a1.y, a1.w, '重建放大 A = J = 2（式 3）', 'RestartJobSet 16 Pod vs RestartJob 8 Pod', '2×', '形态 P2：J=2 子 Job', { tsize: 11 }));
  body.push(gradCard(UID, 'note', a2.x, a2.y, a2.w, a2.h, '#cbb98d'));
  body.push(dual(a2.x, a2.y, a2.w, '调度吞吐下界 290 pods/s', '16 Pod≈0.055 s · 1000 Pod≈3.45 s', '@15k 节点', '12 万 Pod≈413.8 s（约 6.9 min）', { tsize: 11 }));
  body.push(edge([a1.x + a1.w, 378], [a2.x, 378], { pulse: true, dur: 1.3, delay: 1.6, uid: UID, eid: 'a' }));
  body.push(arrowHead(a2.x, 378, 1, 0));

  body.push(sealBox(36, 424, 648, 42, [
    'RestartJob 受 alpha gate 默认关：默认配置下只有 RestartJobSet 可用（现状与理想的差距，选型时必须知道）',
    '预算判据 c≥b（failure_policy.go:236）：计预算动作 c→c+1，不计预算保持 c；第 b+1 次计预算失败 → ReachedMaxRestarts',
  ], { size: 9 }));
  body.push(cap(36, 486, '这正是 JobSet 文档把 extended failure policy 的动机写成「improve ML training goodput」的原因；时间占比计算归 8.2', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 502, body, { label: '预算传播事件流：十五个事件 M M F M F M F M F M F M M M M，有 podFailurePolicy 联动时只有 F 计预算，作业活到第九个事件共八次重启；无联动时第四个事件一次 M 就命中 c 大于等于 3 终态 Failed；重建放大 A 等于 J 等于 2，调度吞吐 290 pods 每秒' }).svg();
}

/* ============================================================
 * 3.1 §7（afterHeading）— gang 注入三路径 + minMember 数 Pod 不数 rank
 * ============================================================ */
function gangInjection() {
  const UID = 'c3l';
  const body = [];
  body.push(gradDefs(UID, [['v1', '#f7edde', '#f0e1c8'], ['v2', '#eef1f4', '#e2e7ec'], ['kq', '#ecf2ec', '#dfe9df'], ['gpu', '#cbb98d', '#b3a077'], ['pod', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'gang 声明怎么注入调度器：三条路径，不改一行训练代码', { size: 12.5, color: 'var(--ink-soft)' }));

  const paths = [
    ['v1', 'v1：runPolicy.schedulingPolicy', 'minAvailable → PodGroup minMember', 'minResources 未声明时按副本请求聚合', '#cbb98d'],
    ['v2', 'v2：runtime podGroupPolicy', 'Volcano 插件建 PodGroup + Pod 注解', 'Pod 模板必写 schedulerName: volcano', '#aebcd2'],
    ['kq', 'Kueue：queue-name 标签', '不注入 PodGroup，在准入层做 gate', '按配额决定何时 unsuspend（2.2）', '#a9bfa9'],
  ];
  paths.forEach(([g, name, l1, l2, stroke], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 48, 200, 96, stroke));
    body.push(cap(x + 14, 70, name, { size: 10, weight: '650' }));
    body.push(cap(x + 14, 90, l1, { size: 8.5 }));
    body.push(cap(x + 14, 106, l2, { size: 8.5 }));
    body.push(cap(x + 14, 130, i === 0 ? '支持 Volcano / coscheduling' : i === 1 ? 'gang 声明在 runtime，不在 TrainJob' : '唯一需要加的字段就是这个标签', { size: 8, color: 'var(--ink-faint)' }));
  });

  // 两种 Pod 粒度：16 个 GPU 方格在两种切法下总数不变
  body.push(cap(36, 172, '同一个 16 GPU 作业，两种 Pod 粒度注入的 PodGroup 完全不同', { size: 10.5, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'pod', 36, 184, 316, 116, '#cbb98d'));
  body.push(cap(52, 206, '形态 P1：每节点 1 Pod', { size: 11, weight: '650' }));
  body.push(cap(336, 206, 'minMember = 2', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  for (let p = 0; p < 2; p++) {
    const x = 52 + p * 140;
    body.push(`<rect x="${x}" y="216" width="128" height="40" rx="8" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
    body.push(cap(x + 8, 230, `Pod ${p}（8 GPU）`, { size: 8 }));
    for (let k = 0; k < 8; k++) body.push(`<rect x="${x + 8 + k * 14.5}" y="236" width="11" height="11" rx="2" fill="url(#${UID}-gpu)"/>`);
  }
  body.push(cap(52, 278, 'minResources = 2 × 8 = 16 GPU', { mono: true, size: 9.5 }));
  body.push(cap(52, 292, 'v2 torch-distributed 默认形态', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'pod', 368, 184, 316, 116, '#cbb98d'));
  body.push(cap(384, 206, '形态 P2：每 rank 1 Pod', { size: 11, weight: '650' }));
  body.push(cap(668, 206, 'minMember = 16', { mono: true, size: 10, anchor: 'end', color: 'var(--seal-deep)', weight: '650' }));
  for (let p = 0; p < 16; p++) {
    const x = 384 + (p % 8) * 36, y = 216 + Math.floor(p / 8) * 22;
    body.push(`<rect x="${x}" y="${y}" width="30" height="18" rx="5" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
    body.push(`<rect x="${x + 10}" y="${y + 4}" width="10" height="10" rx="2" fill="url(#${UID}-gpu)"/>`);
  }
  body.push(cap(384, 278, 'minResources = 16 × 1 = 16 GPU', { mono: true, size: 9.5 }));
  body.push(cap(384, 292, 'gang 与重建计算用这个形态', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sunkBox(36, 316, 648, 26, 'minResources = Σ count_s × requests_s（式 4）—— 两种粒度都得 16 GPU，资源不变式与 Pod 怎么切无关'));
  body.push(sealBox(36, 354, 648, 42, [
    '坑：形态 P1 下把 minMember 写成 16（按 rank 数填）→ 作业只有 2 个 Pod，调度器永远凑不齐 → 无限 Pending',
    'minMember 小于总 Pod 数允许部分准入，那是弹性作业的语义（2.1 §4）；固定拓扑作业 minMember = 全部 Pod 数',
  ]));
  body.push(cap(36, 416, 'gang 的资源不变式落在 minResources 上，minMember 只是 Pod 计数；要弹性请走 3.2，由 rendezvous 承担成员变化', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 432, body, { label: 'gang 注入三路径：v1 schedulingPolicy minAvailable 到 PodGroup、v2 runtime podGroupPolicy 加 schedulerName volcano、Kueue queue-name 标签在准入层做 gate；形态 P1 两个 Pod 各 8 GPU minMember 2，形态 P2 十六个 Pod 各 1 GPU minMember 16，minResources 都等于 16 GPU' }).svg();
}

/* ============================================================
 * 3.2 §2（block 0）— torch elastic 三层执行结构
 * ============================================================ */
function elasticThreeLayer() {
  const UID = 'c3c';
  const body = [];
  body.push(gradDefs(UID, [['plat', '#f7edde', '#f0e1c8'], ['agent', '#f4f0e3', '#ece4d0'], ['rdzv', '#eef1f4', '#e2e7ec'], ['wg', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '成员可变的作业怎么达成一致：平台管节点、agent 管进程、rendezvous 管名单', { size: 12.5, color: 'var(--ink-soft)' }));

  const steps = [
    ['plat', 'job manager（平台层）', 'K8S 控制器 / Ray / Slurm：增删节点', 'gang 失败或换节点', '平台决定'],
    ['agent', 'elastic agent（每节点一个）', 'torchrun 即其入口：监控 local worker group', 'worker 崩溃重启', '进程层'],
    ['rdzv', 'rendezvous backend', 'c10d TCPStore（推荐）/ etcd-v2 / etcd', '成员名单 + rank 分配', '协商层'],
    ['wg', 'local worker group', '每节点 nproc-per-node 个训练进程', 'RANK/WORLD_SIZE 由 agent 注入', '8 进程/节点'],
  ];
  steps.forEach(([g, name, sub, metric, msub], i) => {
    const y = 48 + i * 64;
    body.push(gradCard(UID, g, 36, y, 372, 50, i === 3 ? '#a9bfa9' : '#c6c0af'));
    body.push(dual(36, y, 372, name, sub, metric, msub, { tsize: 11.5 }));
    if (i < 3) {
      const d = `M 222 ${y + 50} V ${y + 64}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.35, 1.0));
      body.push(arrowHead(222, y + 64, 0, 1));
    }
  });
  body.push(cap(36, 314, '节点离开/到达 → agent 通知全组 → 触发 re-rendezvous', { size: 9 }));
  body.push(cap(36, 332, '协商期节点崩溃：自动与剩余健康节点重协商', { size: 9 }));

  // 右栏
  body.push(gradCard(UID, 'note', 436, 48, 248, 116, '#cbb98d'));
  body.push(cap(452, 70, 'rendezvous 五性质', { size: 11, weight: '650' }));
  [['Barrier', '凑齐 max 立即完成'], ['Exclusivity', '只有一个有效成员组'], ['Consistency', 'rank 不稳定，会变'], ['Fault-tolerance', '协商期故障不终止'], ['Shared KV store', '组成员共享的交换通道']].forEach(([k, v], i) => {
    body.push(cap(452, 88 + i * 15, k, { mono: true, size: 8 }));
    body.push(cap(556, 88 + i * 15, v, { size: 8 }));
  });

  body.push(gradCard(UID, 'note', 436, 176, 248, 88, '#cbb98d'));
  body.push(cap(452, 198, '超时与心跳（官方默认）', { size: 11, weight: '650' }));
  body.push(cap(452, 216, 'join 600 s · last_call 30 s · close 30 s', { mono: true, size: 8.5 }));
  body.push(cap(452, 232, '心跳 5 s × 3 次', { mono: true, size: 8.5 }));
  body.push(cap(452, 250, '→ 失效判定上界 15 s', { size: 9, color: 'var(--seal-deep)', weight: '650' }));

  body.push(gradCard(UID, 'note', 436, 276, 248, 64, '#cbb98d'));
  body.push(cap(452, 298, '平台读这三个值做重启预算监控', { size: 10, weight: '650' }));
  body.push(cap(452, 316, 'TORCHELASTIC_RESTART_COUNT', { mono: true, size: 8 }));
  body.push(cap(452, 330, 'MAX_RESTARTS / RUN_ID（与 3.1 §6 计数器结构相同）', { size: 8 }));

  body.push(sealBox(36, 356, 648, 42, [
    '扩容与缩容一样：全部存量 worker 停止、组新 WorkerGroup、新 RANK/WORLD_SIZE —— 不是往现有组里加几个进程',
    '官方逐字「all existing workers are stopped」；脚本契约 load_checkpoint → initialize → train → save_checkpoint',
  ]));
  body.push(cap(36, 418, 'RANK / WORLD_SIZE 不可硬编，LOCAL_WORLD_SIZE 同样约束（所有节点跑相同数量的本地 worker）', { size: 9.5 }));
  body.push(cap(36, 436, 'backend 推荐 c10d（TCPStore，无第三方依赖）；etcd 已标 Legacy 将移除（PyTorch 2.15），v1 rdzvBackend 枚举仍留三值', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 452, body, { label: 'torch elastic 三层结构：job manager 平台层增删节点并决定 gang 失败或换节点，elastic agent 每节点监控 worker group 并参与 rendezvous，backend c10d 推荐完成成员名单与 rank 分配，local worker group 由 agent 注入环境变量；五性质与超时默认值，扩容缩容均全停存量 worker' }).svg();
}

/* ============================================================
 * 3.2 §4（afterHeading）— 重建时间：48.6 s 对 113.6 s，弹性省在哪一段
 * ============================================================ */
function rendezvousRebuild() {
  const UID = 'c3d';
  const body = [];
  body.push(gradDefs(UID, [['ev', '#f8ebe6', '#f1d8cf'], ['stop', '#f4f0e3', '#ece4d0'], ['rdzv', '#eef1f4', '#e2e7ec'], ['load', '#f7edde', '#f0e1c8'], ['comm', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['soft', '#c9c4b8', '#b8b3a7']]));

  body.push(cap(36, 28, '每次成员变化 = 全组重启 + 重新协商 + 读档：弹性省的是「存量 Pod 不重建」这一段', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['ev', 'scale 事件', '抢占 / 维护驱逐 / HPA'],
    ['stop', '存量 worker 全停', 't_stop = 5 s'],
    ['rdzv', 're-rendezvous', '新 RANK / WORLD_SIZE'],
    ['load', '按新网格读档', 't_load = 5.6 s（DCP）'],
    ['comm', 'NCCL 重建', 't_comm = 8 s'],
  ];
  steps.forEach(([g, title, sub], i) => {
    const x = 36 + i * 134;
    body.push(gradCard(UID, g, x, 48, 122, 56, i === 0 ? '#cf9d92' : '#c6c0af'));
    body.push(`<text class="dia-title" x="${x + 61}" y="70" text-anchor="middle" font-size="${i === 2 ? 10 : 10.5}">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + 61}" y="90" text-anchor="middle" font-size="8">${sub}</text>`);
    if (i < 4) {
      body.push(edge([x + 122, 76], [x + 134, 76], { pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `e${i}` }));
      body.push(arrowHead(x + 134, 76, 1, 0));
    }
  });

  // 图例（五段颜色）
  const legend = [[36, '#c9c4b8', '全停 5 s'], [130, 'var(--seal)', 'barrier 等待 30 s'], [270, '#cbb98d', '新 Pod 就绪 95 s'], [410, '#aebcd2', '读档 5.6 s'], [520, '#a9bfa9', '通信重建 8 s']];
  legend.forEach(([x, fill, label]) => {
    body.push(`<rect x="${x}" y="118" width="13" height="13" rx="3" fill="${fill}"/>`);
    body.push(cap(x + 19, 129, label, { size: 8.5 }));
  });

  // 两条 R_event 堆叠时间条（同一比例 3.345 px/s）
  const X0 = 250, S = 380 / 113.6;
  const segsDown = [[5, '#c9c4b8'], [30, 'var(--seal)'], [0, '#cbb98d'], [5.6, '#aebcd2'], [8, '#a9bfa9']];
  const segsUp = [[5, '#c9c4b8'], [0.05, 'var(--seal)'], [95, '#cbb98d'], [5.6, '#aebcd2'], [8, '#a9bfa9']];
  [[150, segsDown, '缩容 4→2 节点（未凑齐 max）', '48.6 s'], [186, segsUp, '扩容 2→4 节点（凑齐 max，立即）', '113.6 s']].forEach(([y, segs, label, total], r) => {
    body.push(cap(240, y + 14, label, { size: 9, anchor: 'end' }));
    let cx = X0;
    segs.forEach(([v, fill], i) => {
      const w = Math.max(v * S, 0.8);
      body.push(`<rect class="sig-bar" style="--i:${(r * 0.3 + i * 0.15).toFixed(2)}" x="${cx.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="20" rx="2" fill="${fill}"/>`);
      cx += w;
    });
    body.push(cap(cx + 8, y + 14, total, { mono: true, size: 10.5, weight: '650', color: r ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(250, 224, '新 Pod 就绪 95 s = 调度 20 + 镜像 60 + 启动 15（镜像无缓存档）；缩容与存量故障不新增 Pod，这一段为 0', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealBox(36, 238, 648, 42, [
    'barrier 不对称：凑齐 max 立即完成（t_rdzv≈0）；只达 min 须等 last_call_timeout 30 s 才关闭 barrier',
    '所以「缩容到非 max 规模」比「扩容到 max」多付一段等待 —— 这是表里 48.6 s 含 30 s 等待的原因',
  ]));

  body.push(gradCard(UID, 'note', 36, 296, 316, 60, '#cbb98d'));
  body.push(dual(36, 296, 316, '命题 1：弹性恢复时间界', 'R_full − R_elastic ≥ t_pod − t_lc（式 3）', '≥ 65 s', '95 − 30 = 65，表中实际差恰 65', { tsize: 11, hot: true }));
  body.push(gradCard(UID, 'note', 368, 296, 316, 60, '#cbb98d'));
  body.push(dual(368, 296, 316, '扩容不省：仍付 t_pod = 95 s', '弹性与全重启同量级（113.6 对 113.6）', '收益在缩容', '与存量故障（不新增 Pod）', { tsize: 11 }));

  // goodput 三档
  body.push(cap(36, 380, 'goodput（式 4）：τ_ckpt=300 s、每小时 1 次编排事件（负载/抢占驱动，不是硬件故障率）', { size: 9.5 }));
  [['弹性缩容', '94.48%', '1−G = 198.6/3600 = 5.52%', 'comm'], ['非弹性全重建', '92.68%', '1−G = 263.6/3600 = 7.32%', 'stop'], ['预知缩容先存档', '98.65%', '丢失工作 150 s → ~0，只剩 1.35%', 'load']].forEach(([name, val, note, g], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 392, 200, 56, i === 2 ? '#a9bfa9' : '#c6c0af'));
    body.push(cap(x + 14, 412, name, { size: 9.5, weight: '650' }));
    body.push(cap(x + 186, 414, val, { mono: true, size: 13, anchor: 'end', weight: '650', color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(x + 14, 436, note, { size: 8 }));
  });
  body.push(cap(36, 470, '两项独立的成本：R_event 是恢复动作占用的时间，τ_ckpt/2 是重算丢失进度的时间 —— 压 R 靠免 Pod 重建，压丢失靠缩短存档间隔', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 486, body, { label: '弹性 rendezvous 重建流水线：scale 事件触发存量 worker 全停 5 秒、re-rendezvous 分配新 rank、按新网格读档 5.6 秒、NCCL 重建 8 秒；缩容 48.6 秒对扩容 113.6 秒，命题 1 弹性时间界大于等于 65 秒，goodput 弹性 94.48% 非弹性 92.68% 预知先存档 98.65%' }).svg();
}

/* ============================================================
 * 3.2 §5（afterHeading）— K8S 弹性四条路径与一个断层
 * ============================================================ */
function elasticFourPaths() {
  const UID = 'c3m';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['cool', '#eef1f4', '#e2e7ec'], ['soft', '#f3f1ea', '#e8e5dc'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'K8S 上谁能增删节点：四条路径，一条断层（版本状态 2026-11-29 核实）', { size: 12.5, color: 'var(--ink-soft)' }));

  const lanes = [
    ['ok', 'Trainer v1 elasticPolicy', 'min:max 区间注入 PET_NNODES · HPA 调 Worker.replicas', '指标须随副本增而降，否则反向调节', '支持', '#a9bfa9', false],
    ['bad', 'Trainer v2 TrainJob', 'numNodes 固定整数 · 静态 PET_* · 没有 elasticPolicy 对应物', 'torch.go:135 与 trainjob_types.go:276 两处 TODO', '不支持', '#cf9d92', true],
    ['cool', 'Ray Train elastic', '按 max 请求、按 min 起训 · resize 决策默认 60 s', 'KubeRay + Cluster Autoscaler/Karpenter 供节点', '支持', '#aebcd2', false],
    ['soft', 'Horovod elastic', 'min-np/max-np · 600 s 超时 · 内存 State.commit 回滚', '2026-09-17 owner 归档 read-only，只作历史对照', '已归档', '#c6c0af', false],
  ];
  lanes.forEach(([g, name, l1, l2, verdict, stroke, hot], i) => {
    const y = 48 + i * 84;
    body.push(gradCard(UID, g, 36, y, 648, 74, stroke));
    body.push(`<text class="dia-title" x="52" y="${y + 24}" font-size="12.5"${hot ? ' fill="var(--seal-deep)"' : ''}>${name}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 44}" font-size="9">${l1}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 62}" font-size="8.5">${l2}</text>`);
    body.push(`<rect x="596" y="${y + 14}" width="72" height="24" rx="12" fill="${hot ? 'url(#c3m-seal)' : 'var(--paper-sunk)'}" stroke="${stroke}"/>`);
    body.push(cap(632, y + 30, verdict, { size: 10, anchor: 'middle', weight: '650', color: hot ? 'var(--paper-raised)' : 'var(--ink-soft)' }));
  });

  body.push(sealBox(36, 392, 648, 42, [
    '断层不是「JobSet 完全没有弹性」：ElasticJobSet gate 已有（KEP-463，子 Job parallelism/completions 可变，最终一致 + 应用同步）',
    '但它 alpha 默认关、replicas 可变留作 future work；Ray 的 max_failures 默认 0 = 禁用失败重试，弹性必须显式设正整数',
  ], { size: 9 }));
  body.push(cap(36, 456, '截至 2026-11-29，K8S 上 PyTorch 弹性的现成路径 = v1 elasticPolicy 或 Ray Train；v2 须等 torch 插件接线 + gate 毕业', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 472, body, { label: 'K8S 弹性四条路径：Trainer v1 elasticPolicy 支持 min:max 区间与 HPA，Trainer v2 TrainJob 不支持弹性只有固定 numNodes 与两处 TODO，Ray Train 按 max 请求按 min 起训 resize 默认 60 秒，Horovod 已归档只作历史对照；JobSet ElasticJobSet alpha 默认关，Ray max_failures 默认 0' }).svg();
}

/* ============================================================
 * 3.2 §6（afterHeading）— 配额/准入/占用三个数 + break-even
 * ============================================================ */
function elasticResourceBreakEven() {
  const UID = 'c3n';
  const body = [];
  body.push(gradDefs(UID, [['a', '#f7edde', '#f0e1c8'], ['b', '#eef1f4', '#e2e7ec'], ['free', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['pa', '#e8c9a8', '#d9b48c'], ['pb', '#c9d2de', '#aebcd2'], ['pf', '#cfe0cf', '#b7d0b7']]));

  body.push(cap(36, 28, '弹性作业占多少卡：配额、准入、运行是三个不同的数（池 64 卡）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 池占用条：A 实际 16 + B 32 + 空闲 16 = 64
  const PX = 36, PW = 648, u = PW / 64;
  body.push(cap(36, 52, '运行态：A 当前 2 节点 16 卡 + B 固定 4 节点 32 卡 = 占用 48 卡，分配率 48/64 = 0.75', { size: 9.5 }));
  body.push(`<rect class="sig-bar" style="--i:0" x="${PX}" y="62" width="${16 * u}" height="26" rx="4" fill="url(#${UID}-pa)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.15" x="${PX + 16 * u}" y="62" width="${32 * u}" height="26" rx="4" fill="url(#${UID}-pb)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="${PX + 48 * u}" y="62" width="${16 * u}" height="26" rx="4" fill="url(#${UID}-pf)"/>`);
  body.push(cap(PX + 8 * u, 79, 'A 占用 16', { size: 9, anchor: 'middle' }));
  body.push(cap(PX + 32 * u, 79, 'B 占用 32', { size: 9, anchor: 'middle' }));
  body.push(cap(PX + 56 * u, 79, '空闲 16', { size: 9, anchor: 'middle' }));

  // 三个数
  const three = [['配额预留', '32 卡', '按 a_max·g：队列须容得下峰值', 'a'], ['gang 准入下界', '8 卡', '按 a_min·g：凑齐 min 即可起训', 'free'], ['运行占用', '16 卡', '按 a·g：实际绑定的卡', 'b']];
  three.forEach(([name, val, note, g], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 104, 200, 72, '#c6c0af'));
    body.push(cap(x + 14, 126, name, { size: 10.5, weight: '650' }));
    body.push(cap(x + 186, 128, val, { mono: true, size: 14, anchor: 'end', weight: '650', color: 'var(--seal-deep)' }));
    body.push(cap(x + 14, 150, note, { size: 8.5 }));
    body.push(cap(x + 14, 166, i === 0 ? '否则扩不上去' : i === 1 ? '2.1 的 all-or-nothing 在 min 档成立' : '弹性把「按 max 预留」换成「按实际占用」', { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(sunkBox(36, 190, 648, 26, '可借额度 = (a_max − a)·g = (4 − 2) × 8 = 16 卡（式 5）—— 恰好等于池空闲量，可被 cohort 内其他作业借走'));

  // break-even 轴
  body.push(cap(36, 240, '伸缩频率的 break-even（式 6）：收益 = 平均释放 12 卡，成本随事件率线性涨', { size: 10.5, color: 'var(--ink-soft)' }));
  const AX = 160, AW = 500, kmax = 70, kx = (k) => AX + k / kmax * AW;
  body.push(`<rect x="${AX}" y="256" width="${kx(13.6) - AX}" height="24" rx="4" fill="url(#${UID}-free)"/>`);
  body.push(`<rect x="${kx(13.6)}" y="256" width="${AX + AW - kx(13.6)}" height="24" rx="4" fill="url(#${UID}-seal)" opacity="0.28"/>`);
  body.push(`<line class="dia-edge strong" x1="${AX}" y1="288" x2="${AX + AW}" y2="288"/>`);
  [0, 13.6, 30, 60, 70].forEach((k) => {
    body.push(`<line class="dia-edge" x1="${kx(k)}" y1="283" x2="${kx(k)}" y2="293"/>`);
    body.push(cap(kx(k), 306, k === 13.6 ? 'k*=13.6' : String(k), { mono: true, size: 8, anchor: 'middle', color: k === 13.6 ? 'var(--seal-deep)' : undefined }));
  });
  body.push(cap(150, 272, '事件率 k（次/h）', { size: 9, anchor: 'end' }));
  body.push(cap(kx(6.8), 272, '划算', { size: 9, anchor: 'middle', weight: '650' }));
  body.push(cap(kx(42), 272, '净亏：成本超过收益', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge dash" x1="${kx(60)}" y1="248" x2="${kx(60)}" y2="288" stroke="var(--seal)"/>`);
  body.push(cap(kx(60), 244, 'Ray 默认每 60 s 决策一次', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 330, 'k* = 3600 × 12 / (16 × 198.6) = 13.6 次/h → 伸缩间隔须 ≥ 3600/13.6 ≈ 264.8 s（约 4.4 min）', { mono: true, size: 9.5 }));
  body.push(cap(36, 348, '每事件成本 16×198.6/3600 ≈ 0.8827 GPU·h；若每次决策都触发伸缩，k=60 次/h 成本 52.96 GPU·h/h，远超收益 12 GPU·h/h，净亏 40.96 GPU·h/h', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(sealBox(36, 364, 648, 42, [
    '坑：式 (6) 的收益项假设「释放即被用」。池本身空闲、没有别的作业排队时，释放 12 卡无人接手，收益为 0 而伸缩成本照付',
    '弹性收益只在满负荷/有排队的池里成立；决策间隔 ≠ 事件频率，平台要用阈值/滞回把实际事件率压到 k* 以下',
  ], { size: 9 }));
  body.push(cap(36, 428, '利用率对照：非弹性固定占 32 卡时 u_GPU(A) = 20/32 = 0.625；弹性即时跟随需求时 = 1（无滞后上界），平均释放 12 卡', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 444, body, { label: '弹性资源三个数：配额预留按 max 32 卡、gang 准入按 min 8 卡、运行占用按实际 16 卡，池 64 卡中 B 占 32 空闲 16 分配率 0.75；可借额度 16 卡；break-even 事件率 k 星 13.6 次每小时对应间隔 264.8 秒，Ray 每 60 秒决策若每次伸缩净亏 40.96 GPU 小时每小时' }).svg();
}

/* ============================================================
 * 3.3 §2（afterHeading）— 存档字节数、最优间隔与 staging 两段
 * ============================================================ */
function ckptBytesInterval() {
  const UID = 'c3o';
  const body = [];
  body.push(gradDefs(UID, [['n', '#f7edde', '#f0e1c8'], ['b', '#f4f0e3', '#ece4d0'], ['shard', '#ecf2ec', '#dfe9df'], ['block', '#f8ebe6', '#f1d8cf'], ['async', '#eef1f4', '#e2e7ec'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b8b3a7']]));

  body.push(cap(36, 28, '一份存档 5.7 TB：多久存一次，取决于 GPU 真正停多久', { size: 12.5, color: 'var(--ink-soft)' }));

  // 字节数因子链
  const chain = [['n', 36, 180, '参数量 N = 405B', 'bf16 + fp32 master + 两阶矩'], ['b', 252, 180, 'B_ckpt = 14N', '5.67×10¹² bytes ≈ 5.7 TB'], ['shard', 478, 206, '每卡分片 0.35 GB', 'herd 披露带内：每 GPU 1 MB–4 GB']];
  chain.forEach(([g, x, w, title, sub], i) => {
    body.push(gradCard(UID, g, x, 48, w, 60, i === 2 ? '#a9bfa9' : '#cbb98d'));
    body.push(`<text class="dia-title${i === 1 ? ' dia-mono' : ''}" x="${x + w / 2}" y="72" text-anchor="middle" font-size="12">${title}</text>`);
    body.push(`<text class="dia-sub${i === 1 ? ' dia-mono' : ''}" x="${x + w / 2}" y="92" text-anchor="middle" font-size="8.5">${sub}</text>`);
  });
  [[216, 252, '×14'], [432, 478, '÷16384']].forEach(([a, b, op], i) => {
    body.push(edge([a, 78], [b, 78], { pulse: true, dur: 1.1, delay: i * 0.4, uid: UID, eid: `f${i}` }));
    body.push(arrowHead(b, 78, 1, 0));
    body.push(cap((a + b) / 2, 68, op, { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 128, '存档成本拆两段：δ = δ0 + δ1（式 4）—— 只有 GPU 可见的 δ0 进最优间隔', { size: 10.5, color: 'var(--ink-soft)' }));

  // 阻塞 vs 异步
  body.push(gradCard(UID, 'block', 36, 138, 316, 100, '#cf9d92'));
  body.push(cap(52, 160, '阻塞写：整段写盘 GPU 都停', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.1" x="52" y="170" width="196" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(256, 181, 'δ0 = 2.8 s', { mono: true, size: 9 }));
  body.push(cap(52, 214, 'T* = 236.6 s（约 4 分钟）', { mono: true, size: 9.5 }));
  body.push(cap(52, 230, '单作业带宽需求 24.0 GB/s', { mono: true, size: 9.5, weight: '650' }));

  body.push(gradCard(UID, 'async', 368, 138, 316, 100, '#aebcd2'));
  body.push(cap(384, 160, '异步：只有 staging 拷贝停', { size: 11, weight: '650' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="384" y="170" width="21" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.45" x="407" y="170" width="196" height="14" rx="3" fill="url(#${UID}-soft)"/>`);
  body.push(cap(384, 198, 'δ0 = 0.3 s（GPU 可见）+ δ1 = 2.8 s（后台写盘）', { size: 8.5 }));
  body.push(cap(384, 214, 'T* = 77.5 s（δ1 期间 GPU 继续训练）', { mono: true, size: 9.5 }));
  body.push(cap(384, 230, '单作业带宽需求 73.2 GB/s', { mono: true, size: 9.5, weight: '650', color: 'var(--seal-deep)' }));

  // 带宽需求对比条
  body.push(cap(36, 260, '单作业带宽需求 = B_ckpt / T*：异步把存档频率提 3.06 倍，带宽需求同倍数涨', { size: 10 }));
  [['阻塞 24.0', 24.0, '#c9c4b8'], ['异步 73.2', 73.2, 'var(--seal)']].forEach(([lab, v, fill], i) => {
    const y = 270 + i * 24;
    body.push(cap(150, y + 12, lab, { mono: true, size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(0.5 + i * 0.2).toFixed(2)}" x="160" y="${y}" width="${(v / 73.2 * 300).toFixed(1)}" height="15" rx="3" fill="${fill}"/>`);
    body.push(cap(160 + v / 73.2 * 300 + 8, y + 12, `${v} GB/s`, { mono: true, size: 9.5, color: i ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(sunkBox(36, 322, 648, 26, 'T* = √(2·δ0·MTBF)（式 3）：δ1 期间 GPU 在继续训练，不算停顿，所以不进最优间隔'));
  body.push(sealBox(36, 360, 648, 42, [
    '异步的红利不是免费的：它把 GPU 停顿换成存储带宽需求（24.0 → 73.2 GB/s，×3.06）',
    '73.2 GB/s 远小于 Tectonic 可持续 2 TB/s，单作业看起来毫无压力；压力来自并发（§5）',
  ]));
  body.push(cap(36, 422, '写盘下界 5.67/2 ≈ 2.8 s 是 δ1 的集群级量级，也是 §4 逐跳分解的终点、§5 争用窗口的单作业项', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 438, body, { label: '存档字节数因子链：405B 参数乘 14 得 5.67 乘 10 的 12 次方字节约 5.7 TB，除以 16384 卡得每卡 0.35 GB；阻塞写 δ0 等于 2.8 秒最优间隔 236.6 秒带宽需求 24.0 GB/s，异步 δ0 等于 0.3 秒最优间隔 77.5 秒带宽需求 73.2 GB/s，只有 δ0 进最优间隔' }).svg();
}

/* ============================================================
 * 3.3 §4（block 0）— 存储路径逐跳：D2H / NIC / 存储 fabric
 * ============================================================ */
function ckptStoragePath() {
  const UID = 'c3e';
  const body = [];
  body.push(gradDefs(UID, [['gpu', '#f8ebe6', '#f1d8cf'], ['pin', '#f7edde', '#f0e1c8'], ['fab', '#eef1f4', '#e2e7ec'], ['ssd', '#ecf2ec', '#dfe9df'], ['row', '#fbf7ef', '#f4ecdd'], ['note', '#f3f1ea', '#e8e5dc'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '存档字节走三跳：每卡专属的两跳能并行，全 fleet 共享的存储跳是瓶颈', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 46, 'Llama-3 405B · 16384 卡 · 一份存档 5.7 TB · 每卡分片 0.35 GB（pinned D2H 50 GB/s 为教学值）', { size: 9 }));

  const hops = [['gpu', 36, 140, 'GPU HBM', '每卡 0.35 GB', 12], ['pin', 232, 150, 'CPU pinned buffer', 'staging 暂存 · 每节点 2.8 GB', 10.5], ['fab', 438, 130, '存储 fabric', '全 fleet 共享 2 TB/s', 11], ['ssd', 624, 60, 'SSD', '条带/副本', 11]];
  hops.forEach(([g, x, w, title, sub, ts]) => {
    body.push(gradCard(UID, g, x, 64, w, 60, g === 'gpu' ? '#cf9d92' : g === 'ssd' ? '#a9bfa9' : '#c6c0af'));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="88" text-anchor="middle" font-size="${ts}">${title}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="106" text-anchor="middle" font-size="${w < 100 ? 7 : 8}">${sub}</text>`);
  });
  [[176, 232, '跳1 D2H', 204, 0], [382, 438, '跳2 NIC', 410, 0.5], [568, 624, '跳3 盘', 596, 1.0]].forEach(([a, b, lab, cx, delay], i) => {
    body.push(edge([a, 94], [b, 94], { pulse: true, strong: true, dur: 1.2, delay, uid: UID, eid: `h${i}` }));
    body.push(arrowHead(b, 94, 1, 0));
    body.push(cap(cx, 58, lab, { size: 8.5, anchor: 'middle' }));
  });

  // 逐跳三行
  const rows = [
    ['跳1 PCIe Gen5 x16 pinned', '0.35/50 ≈ 7 ms/卡', '每卡专属 · 聚合 16384×50 = 819 TB/s', '理论 64 GB/s 下约 5.4 ms', false],
    ['跳2 节点 NIC 上传', '2.8/50 ≈ 56 ms/节点', '每节点专属 · 聚合 2048×50 ≈ 102 TB/s', '教学假设单 400 Gbps NIC', false],
    ['跳3 存储落盘（共享瓶颈）', '5.67/2 ≈ 2.8 s', '全 fleet 共享 · 恒为 2 TB/s', '即 training 7.4 写盘下界', true],
  ];
  rows.forEach(([name, time, par, note, hot], i) => {
    const y = 146 + i * 36;
    body.push(gradCard(UID, hot ? 'note' : 'row', 36, y, 648, 30, hot ? '#cf9d92' : '#cbb98d', 6));
    body.push(cap(52, y + 13, name, { size: 9.5, weight: '650' }));
    body.push(cap(250, y + 13, time, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : undefined, weight: hot ? '650' : undefined }));
    body.push(cap(400, y + 13, par, { size: 8.5 }));
    body.push(cap(52, y + 25, note, { size: 7.5, color: 'var(--ink-faint)' }));
  });

  // δ0 / δ1 括弧
  body.push(`<path class="dia-edge strong" d="M 106 262 V 274 H 307 V 262" stroke="var(--seal)"/>`);
  body.push(cap(206, 290, 'δ0：GPU 可见停顿（staging D2H 段）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)', weight: '650' }));
  body.push(`<path class="dia-edge strong" d="M 307 262 V 274 H 654 V 262"/>`);
  body.push(cap(480, 290, 'δ1：后台写盘，不占 GPU（upload 段）', { size: 9, anchor: 'middle' }));
  body.push(cap(36, 312, 'δ0 的 7 ms 是纯拷贝下界；training 7.4 取 δ0=0.3 s 含序列化/planner/集合 sync 开销（差约 40×）—— 优化空间在序列化与同步，不在 PCIe', { size: 9 }));

  body.push(gradCard(UID, 'row', 36, 326, 316, 56, '#cbb98d'));
  body.push(dual(36, 326, 316, '命题 1：稳态吞吐 ≤ min_i r_i', '瓶颈跳 = 存储，比 D2H 聚合低约 400×', '2 TB/s', 'D2H 聚合 819 TB/s', { tsize: 11, hot: true }));
  body.push(gradCard(UID, 'row', 368, 326, 316, 56, '#cbb98d'));
  body.push(dual(368, 326, 316, '异步 staging 把 GPU 从共享瓶颈解绑', '只留在并行跳（D2H）上', '扩存储压 δ1', '扩 PCIe 对 fleet 写盘几乎无感', { tsize: 10.5 }));

  body.push(sealBox(36, 398, 648, 42, [
    'staging 容量：每节点 8×0.35 = 2.8 GB pinned，双缓冲 5.6 GB —— 页锁定不可换出，须预留主机内存，否则 async_save 退化阻塞',
    'NUMA 亲和：buffer 绑 GPU 本地 NUMA（single-numa-node）；跨 socket 取 min(64,40)=40 GB/s，只剩本地 62.5%（教学值）',
  ], { size: 9 }));
  body.push(cap(36, 460, '并发争用窗口 W = Σ_j B_j / BW_store：单作业 2.84 s 看似无压，J 份并发瓜分带宽 —— 可持续条件与临界 J*≈27 见 §5', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 476, body, { label: 'checkpoint 存储路径三跳：GPU HBM 每卡 0.35 GB 经 PCIe D2H 约 7 毫秒进 CPU pinned buffer，节点 2.8 GB 经 NIC 约 56 毫秒上传，全 fleet 5.7 TB 经共享存储 2 TB/s 约 2.8 秒落盘；δ0 是 GPU 可见停顿 δ1 后台写盘，瓶颈跳是存储比 D2H 聚合低 400 倍' }).svg();
}

/* ============================================================
 * 3.3 §5（afterHeading）— 并发争用窗口：W ≤ τ，J*≈27.3
 * ============================================================ */
function ckptContentionWindow() {
  const UID = 'c3f';
  const body = [];
  body.push(gradDefs(UID, [['soft', '#c9c4b8', '#b8b3a7'], ['warm', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228'], ['block', '#eef1f4', '#e2e7ec'], ['async', '#f7edde', '#f0e1c8'], ['scale', '#f8ebe6', '#f1d8cf'], ['note', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '单作业毫无压力，并发就崩：一轮存档清空时间 W 必须 ≤ 存档间隔 τ', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 66, 'W = Σ_j B_j / BW_store（式 7）', { mono: true, size: 9.5 }));
  body.push(cap(36, 82, 'τ = T* = 77.5 s（异步 δ0=0.3 s）', { mono: true, size: 9.5 }));

  const AX = 200, AW = 460;
  const tauX = AX + 0.775 * AW;
  body.push(`<line class="dia-edge dash" x1="${tauX}" y1="90" x2="${tauX}" y2="248" stroke="var(--seal)"/>`);
  body.push(cap(tauX, 84, 'τ = 77.5 s', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  const rows = [
    ['J=1', 2.84, 'soft', 'W₁ = 2.84 s'],
    ['J=20', 56.7, 'soft', '56.7 s ≤ τ 可持续'],
    ['J=27', 76.5, 'warm', '76.5 s ≤ τ（临界内）'],
    ['J=28', 79.4, 'seal', '79.4 s > τ 发散'],
    ['J=30', 85.1, 'seal', '85.1 s > τ 发散'],
  ];
  rows.forEach(([lab, w, tone, note], i) => {
    const y = 96 + i * 30;
    body.push(cap(190, y + 15, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="dia-bar dia-bar-${tone} sig-bar" style="--i:${(i * 0.4).toFixed(1)}" x="${AX}" y="${y}" width="${(w / 100 * AW).toFixed(1)}" height="20" rx="3"/>`);
    body.push(cap(AX + w / 100 * AW + 8, y + 15, note, { mono: true, size: 8.5, color: tone === 'seal' ? 'var(--seal-deep)' : undefined }));
  });

  body.push(sunkBox(36, 254, 648, 26, '命题 2：W ≤ τ ⇔ Σ_j B_j ≤ BW_store·τ —— 注入 > 服务则每轮净增、队列单调发散；W=τ 临界零余量，抖动会累积'));
  body.push(cap(36, 302, 'J* = τ/W₁ = BW_store·τ/B = 77.5/2.84 ≈ 27.3 —— 27 份同规模作业可持续、28 份发散（每份有效带宽降到 BW_store/J）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 326, '频率-容量耦合（式 9）：BW_req = Σ_j B_j/T*_j —— 异步红利把 GPU 停顿换成存储带宽需求', { size: 10 }));
  const coup = [['block', '阻塞 δ0=2.8 s', 'T*=236.6 s · 24.0 GB/s', '#aebcd2'], ['async', '异步 δ0=0.3 s', 'T*=77.5 s · 73.2 GB/s（×3.06）', '#cbb98d'], ['scale', '规模 8× 再叠加', '207 GB/s（×2.83）· 合计 ×8.64', '#cf9d92']];
  coup.forEach(([g, title, sub, stroke], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, g, x, 336, 200, 52, stroke));
    body.push(`<text class="dia-title" x="${x + 100}" y="357" text-anchor="middle" font-size="10.5">${title}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 100}" y="376" text-anchor="middle" font-size="8">${sub}</text>`);
    if (i < 2) {
      body.push(edge([x + 200, 362], [x + 216, 362], { pulse: true, dur: 1.2, delay: 1.2 + i * 0.4, uid: UID, eid: `f${i}` }));
      body.push(arrowHead(x + 216, 362, 1, 0));
    }
  });

  body.push(cap(36, 410, '争用反馈：把异步红利吃回去', { size: 10.5, color: 'var(--seal-deep)', weight: '650' }));
  const fb = ['upload 延迟', 'buffer 不释放', '双缓冲耗尽', 'async_save 阻塞', 'δ0 膨胀停顿回归'];
  fb.forEach((t, i) => {
    const x = 36 + i * 130;
    body.push(gradCard(UID, i === 4 ? 'scale' : 'note', x, 420, 122, 28, i === 4 ? '#cf9d92' : '#cbb98d', 6));
    body.push(cap(x + 61, 438, t, { size: 8.5, anchor: 'middle', color: i === 4 ? 'var(--seal-deep)' : undefined, weight: i === 4 ? '650' : undefined }));
    if (i < 4) {
      body.push(edge([x + 122, 434], [x + 130, 434], { pulse: true, dur: 0.9, delay: 1.6 + i * 0.3, uid: UID, eid: `b${i}` }));
      body.push(arrowHead(x + 130, 434, 1, 0));
    }
  });

  body.push(sealBox(36, 462, 648, 42, [
    '对策三条：① 错峰 stagger（峰值 7 TB/s 吸收突发，可持续 2 TB/s 是长期能力）② 存储 QoS per-job 配额 ③ 准入 Σ B_j/τ_j ≤ BW_store',
    '容量规划按 BW_req 预算存储而非单作业峰值 —— 否则作业数或规模一涨，存储先于 GPU 成为瓶颈',
  ], { size: 9 }));
  body.push(cap(36, 524, 'Tectonic（herd [A]）：240 PB / 7500 SSD 服务器 / 可持续 2 TB/s / 峰值 7 TB/s；checkpoint 写入 highly bursty', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 540, body, { label: '并发争用窗口：J 份作业一轮存档清空时间 W 等于总字节除以存储带宽，可持续当且仅当 W 小于等于存档间隔 τ 77.5 秒；临界 J 星约 27.3，27 份可持续 28 份发散；异步压 δ0 使带宽需求涨 3.06 倍，规模 8 倍再涨 2.83 倍，叠加 8.64 倍；争用反馈使异步退化阻塞' }).svg();
}

/* ============================================================
 * 3.3 §6（afterHeading）— 存储拓扑：写多读少与 CRAQ 红利闲置
 * ============================================================ */
function ckptStorageTopology() {
  const UID = 'c3p';
  const body = [];
  body.push(gradDefs(UID, [['ck', '#f7edde', '#f0e1c8'], ['kv', '#eef1f4', '#e2e7ec'], ['row', '#fbf7ef', '#f4ecdd'], ['alt', '#f3f1ea', '#e8e5dc'], ['ok', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['write', '#cbb98d', '#b3a077'], ['read', '#aebcd2', '#9fb0c6']]));

  body.push(cap(36, 28, '存档写多读少：CRAQ 的读扩展红利消费不到，写代价却全付', { size: 12.5, color: 'var(--ink-soft)' }));

  // 读写不对称对比
  body.push(gradCard(UID, 'ck', 36, 48, 316, 84, '#cbb98d'));
  body.push(cap(52, 70, 'checkpoint：写多读少', { size: 11, weight: '650' }));
  body.push(cap(52, 88, '周期性写、只在故障时读一次', { size: 9 }));
  body.push(cap(52, 112, '写', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.1" x="70" y="102" width="180" height="11" rx="3" fill="url(#${UID}-write)"/>`);
  body.push(cap(258, 112, '读', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="276" y="102" width="40" height="11" rx="3" fill="url(#${UID}-read)"/>`);

  body.push(gradCard(UID, 'kv', 368, 48, 316, 84, '#aebcd2'));
  body.push(cap(384, 70, 'KV cache：读多写少', { size: 11, weight: '650' }));
  body.push(cap(384, 88, '写一次、命中读多次', { size: 9 }));
  body.push(cap(384, 112, '写', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="402" y="102" width="40" height="11" rx="3" fill="url(#${UID}-write)"/>`);
  body.push(cap(450, 112, '读', { size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="468" y="102" width="180" height="11" rx="3" fill="url(#${UID}-read)"/>`);

  // 三类后端
  body.push(cap(52, 152, '后端', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(240, 152, '接口', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(330, 152, '写路径', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(500, 152, '一致性', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(580, 152, 'checkpoint 适配', { size: 8.5, color: 'var(--ink-faint)' }));
  const backs = [
    ['并行文件系统（Tectonic/Lustre）', 'POSIX', '条带跨多 OST/服务器', '强一致', '写多读少贴合', false],
    ['对象存储（S3 兼容）', 'PUT/GET/multipart', '每对象 multipart 并行上传', '最终一致', '容量弹性、按对象寻址', false],
    ['3FS 式 CRAQ', 'FUSE/USRBIO', 'write-all 逐节点传播、全副本', '强一致', '读扩展红利闲置', true],
  ];
  backs.forEach(([name, iface, wp, cons, fit, warn], i) => {
    const y = 160 + i * 54;
    body.push(gradCard(UID, i % 2 ? 'alt' : 'row', 36, y, 648, 46, warn ? '#cf9d92' : '#c6c0af', 8));
    body.push(cap(52, y + 20, name, { size: 9.5, weight: '650' }));
    body.push(cap(52, y + 36, i === 0 ? 'herd Tectonic 2 TB/s 可持续即此数字' : i === 1 ? 'multipart 把大对象摊到多个后端' : '开源 repo 只有 CRAQ、无 erasure coding', { size: 7.5, color: 'var(--ink-faint)' }));
    body.push(cap(240, y + 20, iface, { mono: true, size: 8 }));
    body.push(cap(330, y + 20, wp, { size: 8.5 }));
    body.push(cap(500, y + 20, cons, { size: 8.5 }));
    body.push(cap(580, y + 20, fit, { size: 8.5, color: warn ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: '650' }));
  });

  body.push(sealBox(36, 336, 648, 42, [
    '对象存储两处陷阱：读-after-write 一致性视实现（恢复读档须确认存档已可见再加载）；',
    '元数据 ops（LIST/HEAD）有速率限制，恢复时批量确认、勿逐 part 轮询 —— 这两处是接口语义问题，不是带宽问题',
  ], { size: 9 }));

  body.push(gradCard(UID, 'ok', 36, 392, 648, 56, '#a9bfa9'));
  body.push(dual(36, 392, 648, '读侧对策（MegaScale [B] §4.4）：同一 DP group 共享 partition', '单 worker 从 HDFS 读共享状态再广播给组内；广播走 NCCL，代价远小于 128 次存储读', '1/128', 'DP=128 时 HDFS 读负载', { tsize: 11.5, hot: true }));
  body.push(cap(36, 470, 'herd Tectonic：240 PB / 7500 台 SSD 服务器 / 可持续 2 TB/s / 峰值 7 TB/s；checkpoint 写入 highly bursty、短时 saturate 存储 fabric', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 486, body, { label: '存储拓扑读写不对称：checkpoint 周期性写故障时读一次属写多读少，KV cache 写一次命中读多次属读多写少；三类后端并行文件系统 POSIX 条带强一致贴合、对象存储 multipart 最终一致有一致性与限流陷阱、3FS 式 CRAQ write-all 全副本读扩展红利闲置；MegaScale DP group 单读广播把 HDFS 读负载降到 1/128' }).svg();
}

/* ============================================================
 * 3.3 §7（block 1）— 续训编排：JobSet restart + checkpoint 加载
 * ============================================================ */
function ckptResumePipeline() {
  const UID = 'c3g';
  const body = [];
  body.push(gradDefs(UID, [['ev', '#f8ebe6', '#f1d8cf'], ['fp', '#f7edde', '#f0e1c8'], ['rs', '#f4f0e3', '#ece4d0'], ['gang', '#eef1f4', '#e2e7ec'], ['load', '#ecf2ec', '#dfe9df'], ['rdzv', '#e9edf2', '#d9e1ea'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['ok', '#a9bfa9', '#8fae8f'], ['bad', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '故障之后怎么续训：把存档加载嵌进 JobSet 重启时间线', { size: 12.5, color: 'var(--ink-soft)' }));

  const steps = [
    ['ev', '故障发生', 'worker / 节点 / 维护驱逐'],
    ['fp', 'failurePolicy 匹配', 'onJobFailureReasons / podFailurePolicy · 五动作（3.1）'],
    ['rs', 'restartStrategy 执行', 'Recreate 删建 / BlockingRecreate 先全删 / InPlaceRestart 原地'],
    ['gang', 'gang 调度（all-or-nothing）', '290 pods/s @15k 节点 · 2048 Pod 调度吞吐下界 ≈ 7 s'],
    ['load', '容器启动 → checkpoint 加载', '读 5.7 TB @2 TB/s ≈ 2.8 s 下界 + H2D + 按新网格 resharding'],
    ['rdzv', 'rendezvous / NCCL 重建 → 续训', '全局游标不动 · 优化器热免 warmup（training 7.4）'],
  ];
  steps.forEach(([g, title, sub], i) => {
    const y = 48 + i * 60;
    body.push(gradCard(UID, g, 36, y, 360, 44, i === 0 ? '#cf9d92' : '#c6c0af', 8));
    body.push(`<text class="dia-title" x="52" y="${y + 18}" font-size="10.5">${title}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 34}" font-size="7.5">${sub}</text>`);
    if (i < 5) {
      const d = `M 216 ${y + 44} V ${y + 60}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.35, 1.0));
      body.push(arrowHead(216, y + 60, 0, 1));
    }
  });

  // 右：restartStrategy × 存档位置矩阵
  body.push(gradCard(UID, 'note', 420, 48, 264, 250, '#cbb98d'));
  body.push(cap(436, 70, 'restartStrategy × 存档位置', { size: 10.5, weight: '650' }));
  ['共享存储', '节点本地', '本地+复制'].forEach((h, c) => body.push(cap(542 + c * 52, 92, h, { size: 8, anchor: 'middle', color: 'var(--ink-faint)' })));
  const matrix = [
    ['Recreate', ['ok', 'bad', 'ok']],
    ['InPlaceRestart', ['ok', 'star', 'ok']],
    ['BlockingRecreate', ['ok', 'bad', 'ok']],
  ];
  matrix.forEach(([rname, cells], r) => {
    const y = 100 + r * 32;
    body.push(cap(436, y + 16, rname, { mono: true, size: 8 }));
    cells.forEach((kind, c) => {
      const x = 520 + c * 52;
      const fill = kind === 'bad' ? 'url(#c3g-bad)' : kind === 'star' ? 'url(#c3g-seal)' : 'url(#c3g-ok)';
      body.push(`<rect class="sig-cell" style="--i:${(0.3 + r * 0.25 + c * 0.1).toFixed(2)}" x="${x}" y="${y}" width="44" height="24" rx="6" fill="${fill}" opacity="${kind === 'ok' ? 0.55 : 0.9}"/>`);
      body.push(cap(x + 22, y + 16, kind === 'bad' ? '✗' : kind === 'star' ? '★' : '✓', { size: 11, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
    });
  });
  body.push(cap(436, 212, '✓ 可用 · ✗ 本地存档随旧节点丢失', { size: 8.5 }));
  body.push(cap(436, 226, '★ 最快：节点不变，直接读本地 SSD，无 fabric 往返', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(436, 250, 'InPlaceRestart 需同名 feature gate（alpha 默认关，3.1 §5）', { size: 8 }));
  body.push(cap(436, 264, '节点级硬件故障必须 Recreate 换节点，本地存档失效', { size: 8 }));
  body.push(cap(436, 278, '存档位置必须和 restartStrategy 的故障域假设匹配', { size: 8, color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'note', 420, 310, 264, 82, '#cbb98d'));
  body.push(cap(436, 332, '加载侧读放大削减（MegaScale）', { size: 10, weight: '650' }));
  body.push(cap(436, 350, '同一 DP group 共享 partition，单 worker 读 HDFS', { size: 8 }));
  body.push(cap(436, 364, '再广播给组内 → DP=128 读负载降到 1/128', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(436, 382, 'H2D 与 D2H 对称：每卡 0.35 GB 约 5–7 ms', { size: 8 }));

  body.push(sealBox(36, 414, 648, 42, [
    '对象存储陷阱：读-after-write 一致性视实现 —— 恢复读档须确认存档已可见再加载；LIST/HEAD 有速率限制，批量确认勿逐 part 轮询',
    '编排只负责「把正确的存档按正确的网格搬到正确的节点」；续训语义见 training 7.4 §1/§5，弹性伸缩的编排接口归 3.2',
  ], { size: 9 }));
  body.push(cap(36, 476, 'NVRx InJob restart（ft_launcher）是另一条作业内重启路径：不必整组重建 Pod，与 InPlaceRestart 的适用故障域相同（节点健康）', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 492, body, { label: '续训编排流水线：故障发生后 JobSet failurePolicy 匹配五动作，restartStrategy 三档执行重建，gang 调度按 290 pods 每秒吞吐下界 2048 Pod 约 7 秒，容器启动后从存储读 5.7 TB 约 2.8 秒加 H2D 与 resharding，rendezvous 重建后续训；restartStrategy 乘存档位置矩阵中 InPlaceRestart 加本地存档最快但只适用节点健康故障' }).svg();
}

/* ============================================================
 * 3.4 §4（block 0）— NVSentinel：GPU 报错到节点回服务全链
 * ============================================================ */
function nvSentinelPipeline() {
  const UID = 'c3h';
  const body = [];
  body.push(gradDefs(UID, [['s0', '#f8ebe6', '#f1d8cf'], ['s1', '#f7edde', '#f0e1c8'], ['s2', '#f4f0e3', '#ece4d0'], ['s3', '#eef1f4', '#e2e7ec'], ['s4', '#e9edf2', '#d9e1ea'], ['s5', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, '从 GPU 报错到节点回服务：一条不需要人介入的流水线（NVSentinel v1.33.0）', { size: 12.5, color: 'var(--ink-soft)' }));

  const steps = [
    ['s0', '① 采集信号', 'health monitors：GPU / syslog / CSP / K8s-object', 'DCGM poll 默认 15 s'],
    ['s1', '② 验证入库', 'platform connectors：验证 + 持久化 + 更新 condition', 'gRPC'],
    ['s2', '③ 判定隔离', 'fault quarantine：CEL 规则判 cordon', '熔断防大规模误隔离'],
    ['s3', '④ 排空负载', 'node drainer：按 namespace 选驱逐模式', 'immediate / allow-completion / 超时删'],
    ['s4', '⑤ 修复硬件', 'fault remediation：drain 后建 maintenance CR', 'GPUReset 秒级 / reboot 分钟级 + 收诊断日志'],
    ['s5', '⑥ 回到服务', 'uncordon：解除不可调度标记', '节点重新可调度'],
  ];
  steps.forEach(([g, title, sub, badge], i) => {
    const y = 48 + i * 64;
    body.push(gradCard(UID, g, 36, y, 380, 50, i === 5 ? '#a9bfa9' : i === 0 ? '#cf9d92' : '#c6c0af'));
    body.push(`<text class="dia-title" x="52" y="${y + 20}" font-size="11.5">${title}</text>`);
    body.push(`<text class="dia-sub" x="52" y="${y + 38}" font-size="8">${sub}</text>`);
    body.push(cap(400, y + 20, badge, { size: 7.5, anchor: 'end', color: 'var(--ink-faint)' }));
    if (i < 5) {
      const d = `M 226 ${y + 50} V ${y + 64}`;
      body.push(`<path class="dia-edge strong" d="${d}"/>`);
      body.push(easePulse(d, i * 0.35, 1.0));
      body.push(arrowHead(226, y + 64, 0, 1));
    }
  });

  // 右栏
  body.push(gradCard(UID, 'note', 440, 48, 244, 88, '#cbb98d'));
  body.push(cap(456, 70, '什么算 fatal', { size: 11, weight: '650' }));
  body.push(cap(456, 88, 'DCGM 错误码的推荐动作 ≠ NONE 即 fatal', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(456, 104, '正好接 gpu 11.3 的 XID 154 五档', { size: 8.5 }));
  body.push(cap(456, 122, 'watches：ECC / Thermal / PCIe replay /', { size: 8 }));
  body.push(cap(456, 134, 'Power / InfoROM / NVLink', { size: 8 }));

  body.push(gradCard(UID, 'note', 440, 148, 244, 96, '#cf9d92'));
  body.push(cap(456, 170, '熔断：流水线的安全阀', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(`<rect x="456" y="180" width="212" height="12" rx="3" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.4" x="456" y="180" width="106" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(562, 206, '5 分钟内 cordon 达总数 50% 即跳闸', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(456, 224, '跳闸后暂停所有事件处理（含 uncordon）', { size: 8 }));
  body.push(cap(456, 238, '大比例同报更可能是监控侧故障', { size: 8 }));

  body.push(gradCard(UID, 'note', 440, 256, 244, 76, '#cbb98d'));
  body.push(cap(456, 278, '训练 namespace 配 allow-completion', { size: 10, weight: '650' }));
  body.push(cap(456, 296, '给 checkpoint 留窗口：触发存档 →', { size: 8.5 }));
  body.push(cap(456, 310, '等 upload 完成 → drain（接 3.3 §5）', { size: 8.5 }));
  body.push(cap(456, 326, '避免「存档写到一半被驱逐」丢工作', { size: 8, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'note', 440, 344, 244, 76, '#cbb98d'));
  body.push(cap(456, 366, 'reset 优先，reboot 兜底', { size: 10, weight: '650' }));
  body.push(cap(456, 384, 'reset 单卡粒度秒级，其余卡继续服务', { size: 8.5 }));
  body.push(cap(456, 398, 'reset 失败或节点级故障才升级 reboot', { size: 8.5 }));
  body.push(cap(456, 414, 'Preflight：准入就注入诊断 init container', { size: 8, color: 'var(--ink-faint)' }));

  // 规模条
  body.push(cap(36, 444, '最大部署 >1,100 节点 / 约 40,000 GPU，每月处理数千万健康事件（约合百万级/日）—— 靠人读 dmesg 再敲 kubectl 不可能', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(sealBox(36, 458, 648, 42, [
    '默认只开 health monitoring —— quarantine / drainer / remediation 经 Helm 渐进开启；NVIDIA 内部部署默认开 full remediation',
    '部署前提：GPU Operator dcgm.enabled=true（直连 DCGM standalone，不是 dcgm-exporter）+ cert-manager',
  ], { size: 9 }));
  body.push(cap(36, 520, 'NPD 只报不治（Event/NodeCondition）；通用治理靠 Descheduler / mediK8S NHC+Poison-Pill / Cluster API MHC，NVSentinel 是 GPU 特化一条龙', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 536, body, { label: 'NVSentinel 故障检测恢复流水线：health monitors 经 DCGM 15 秒 poll 采集，推荐动作非 NONE 即 fatal，platform connectors 验证持久化，fault quarantine 用 CEL 规则 cordon 并有 5 分钟窗口 50% 熔断，node drainer 按 namespace 三模式驱逐，remediation 建 maintenance CR 做秒级 GPUReset 或分钟级 reboot 并收诊断日志，最后 uncordon 回服务' }).svg();
}

/* ============================================================
 * 3.4 §5（afterHeading）— 备机池：期望线性，SLO 分位数不是
 * ============================================================ */
function sparePoolPoisson() {
  const UID = 'c3q';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd'], ['cool', '#aebcd2', '#9fb0c6'], ['seal', '#c4503f', '#a83228'], ['hot', '#ecf2ec', '#dfe9df'], ['cold', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '备机要备多少：期望占用是线性的，SLO 要的分位数不是', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(sunkBox(36, 42, 648, 26, 'E[n_occ] = Λ · T_repair（式 1）：期望占用 = 节点 drainage 率 × 每台占用时长'));

  // Poisson(4) 分布
  body.push(gradCard(UID, 'panel', 36, 82, 648, 166, '#cbb98d'));
  body.push(cap(52, 104, 'Λ=1 节点/h、T_repair=4 h → 期望占用 4 台（Poisson 分布，教学假设）', { size: 9.5 }));
  const P = [0.0183, 0.0733, 0.1465, 0.1954, 0.1954, 0.1563, 0.1042, 0.0595, 0.0298, 0.0132, 0.0053, 0.0019, 0.0006];
  const base = 222;
  P.forEach((p, k) => {
    const h = Math.max(p * 450, 1);
    const x = 70 + k * 44;
    body.push(`<rect class="sig-bar" style="--i:${(k * 0.08).toFixed(2)}" x="${x}" y="${(base - h).toFixed(1)}" width="32" height="${h.toFixed(1)}" rx="3" fill="${k > 6 ? 'url(#c3q-seal)' : 'url(#c3q-cool)'}"/>`);
    body.push(cap(x + 16, 236, String(k), { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(`<line class="dia-edge strong" x1="60" y1="${base}" x2="650" y2="${base}"/>`);
  body.push(cap(656, 236, '占用台数', { size: 7.5, anchor: 'end', color: 'var(--ink-faint)' }));
  [[372, '备 6'], [460, '备 8'], [548, '备 10']].forEach(([x, lab]) => {
    body.push(`<line class="dia-edge dash" x1="${x}" y1="128" x2="${x}" y2="${base}" stroke="var(--seal)"/>`);
    body.push(cap(x, 124, lab, { size: 7.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 124, '朱砂 = 超出备机数的尾部', { size: 8, color: 'var(--seal-deep)' }));

  // 缺口概率三档
  [['备 6 台', '11.1%', '期望 4 台，仍有 11% 概率不够用'], ['备 8 台', '2.1%', '加 margin 覆盖 Poisson 尾'], ['备 10 台', '0.28%', '缺口概率压到千分之三以下']].forEach(([name, val, note], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'panel', x, 260, 200, 44, '#cbb98d', 8));
    body.push(cap(x + 14, 278, name, { size: 9.5, weight: '650' }));
    body.push(cap(x + 186, 280, val, { mono: true, size: 12, anchor: 'end', weight: '650', color: i === 0 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(x + 14, 296, note, { size: 8, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 328, 'Λ 翻倍到 2/h：期望占用 8 台，备 10 台缺口概率回升到 18.4% —— 期望随 drainage 率与修复时间线性扩，不是固定百分比', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'panel', 36, 342, 648, 52, '#cbb98d'));
  body.push(dual(36, 342, 648, '但期望线性，SLO 要的分位数不然', 'Poisson(μ) 高分位数渐近 μ + z√μ → 安全余量 z√(Λ·T_repair) 随 √Λ 增长，而非随 Λ 线性', '买尾的保险', '期望是均值，分位数含渐近余量', { tsize: 11.5 }));

  body.push(gradCard(UID, 'hot', 36, 406, 316, 56, '#a9bfa9'));
  body.push(dual(36, 406, 316, 'hot spare：随时可调度', '驱动已载 · 镜像预拉 · DCGM 健康', '秒到分钟', 'R_replace ≈ 调度 + 容器启动', { tsize: 11 }));
  body.push(gradCard(UID, 'cold', 368, 406, 316, 56, '#aebcd2'));
  body.push(dual(368, 406, 316, 'cold spare：关机/未供给', '另加 provisioning 才能顶上', '分钟到数十分钟', 'Cluster Autoscaler / Karpenter 供给', { tsize: 11 }));

  body.push(sealBox(36, 474, 648, 26, ['备机自身可能有潜伏故障：periodic diag + preflight 准入保证备机健康，否则「顶上的备机也是坏的」会二次重启'], { size: 9 }));

  return scene(720, 516, body, { label: '备机池容量：期望占用等于 drainage 率乘修复时间，Λ 等于 1 每小时修复 4 小时时期望 4 台，Poisson 分布尾部超出备机数的概率备 6 台 11.1% 备 8 台 2.1% 备 10 台 0.28%；Λ 翻倍到 2 期望 8 台备 10 台缺口回升 18.4%；SLO 分位数含 z 根号 Λ 余量随根号 Λ 增长；hot spare 秒到分钟 cold spare 另加 provisioning' }).svg();
}

/* ============================================================
 * 3.4 §7（afterHeading）— R 六环分解：R 主导故障损失
 * ============================================================ */
function recoverySixRings() {
  const UID = 'c3i';
  const body = [];
  body.push(gradDefs(UID, [['r0', '#f8ebe6', '#f1d8cf'], ['r1', '#f7edde', '#f0e1c8'], ['r2', '#f4f0e3', '#ece4d0'], ['r3', '#eef1f4', '#e2e7ec'], ['r4', '#e9edf2', '#d9e1ea'], ['r5', '#ecf2ec', '#dfe9df'], ['note', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b8b3a7'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, '恢复总时间 R 拆成六环：每环平台可观测、可压缩（教学值合计 295 s ≈ 4.9 min）', { size: 12.5, color: 'var(--ink-soft)' }));

  const rings = [
    ['r0', '检测', 'detect', '15 s', 'DCGM poll 15 s'],
    ['r1', '定位', 'locate', '30 s', 'flight recorder'],
    ['r2', '隔离', 'isolate', '60 s', 'cordon + drain'],
    ['r3', '替换', 'replace', '120 s', 'hot spare 调度'],
    ['r4', '重载', 'reload', '10 s', '读档 2.8 s + H2D'],
    ['r5', '重建', 'rebuild', '60 s', 'rendezvous + NCCL'],
  ];
  rings.forEach(([g, cn, en, t, note], i) => {
    const x = 36 + i * 110;
    body.push(gradCard(UID, g, x, 48, 100, 62, i === 3 ? '#cf9d92' : '#c6c0af'));
    body.push(`<text class="dia-title" x="${x + 50}" y="68" text-anchor="middle" font-size="12">${cn}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 50}" y="82" text-anchor="middle" font-size="8">${en}</text>`);
    body.push(`<text class="dia-mono" x="${x + 50}" y="101" text-anchor="middle" font-size="12.5" font-weight="650" fill="${i === 3 ? 'var(--seal-deep)' : 'var(--ink-soft)'}">${t}</text>`);
    body.push(cap(x + 50, 126, note, { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    if (i < 5) {
      body.push(edge([x + 100, 79], [x + 110, 79], { pulse: true, dur: 0.9, delay: i * 0.3, uid: UID, eid: `r${i}` }));
      body.push(arrowHead(x + 110, 79, 1, 0));
    }
  });

  // R 堆叠条（295 s → 619.5 px）
  const segs = [[15, 'var(--seal)'], [30, '#c9c4b8'], [60, '#c9c4b8'], [120, '#cbb98d'], [10, '#aebcd2'], [60, '#a9bfa9']];
  let cx = 36;
  body.push(cap(36, 146, 'R = 15+30+60+120+10+60 = 295 s（XID fatal + allow-completion drain + hot spare）', { mono: true, size: 9.5, weight: '650' }));
  segs.forEach(([v, fill], i) => {
    const w = v * 2.1;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${cx.toFixed(1)}" y="160" width="${w.toFixed(1)}" height="20" rx="2" fill="${fill}"/>`);
    if (w > 40) body.push(cap(cx + w / 2, 174, `${v}`, { mono: true, size: 8.5, anchor: 'middle', color: i === 0 ? 'var(--paper-raised)' : undefined }));
    else body.push(cap(cx + w / 2, 157, `${v}`, { mono: true, size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    cx += w;
  });
  body.push(cap(36, 198, 'replace 120 s 是最大环（hot spare 调度 + 容器启动）；straggler/SDC 的检测环走统计窗口更长，须单独估', { size: 9 }));

  body.push(gradCard(UID, 'note', 36, 212, 316, 62, '#cf9d92'));
  body.push(dual(36, 212, 316, 'R 项：R/MTBF = 295/10⁴', '恢复动作占用的时间比例', '2.95%', '主导项', { tsize: 11.5, hot: true }));
  body.push(gradCard(UID, 'note', 368, 212, 316, 62, '#cbb98d'));
  body.push(dual(368, 212, 316, '丢失工作：(T*/2)/MTBF = 38.7/10⁴', '重算上次存档以来进度的时间比例', '0.39%', '比值 2R/T* ≈ 7.6 → R 主导', { tsize: 10.5 }));
  body.push(edge([352, 243], [368, 243], { pulse: true, strong: true, dur: 1.3, delay: 1.6, uid: UID, eid: 'p' }));
  body.push(arrowHead(368, 243, 1, 0));

  body.push(sealBox(36, 290, 648, 42, [
    'InPlaceRestart + 本地存档把 R 压到 60 s（节点健康故障，跳过 replace + fabric reload）→ R 项 0.60%、比值 1.55，主导性大幅削弱',
    'R 不进最优间隔 T*（式 3 里是可加常数），却决定浪费率的大头 —— 编排主攻方向是压 R，不是压 T',
  ], { size: 9 }));

  // 实测锚三张卡
  const anchors = [
    ['MegaScale [B]', '检测+诊断 <10 min · 追平 <15 min', '追平含 T/2 重算，非纯 R，不可直接比大小'],
    ['Unicron [B]', '人工 68 min = 30 hang 检测 + 9 resubmit', '+ 14 env/CUDA 重建 + 15 recompute（另计）'],
    ['Llama3 [A]', '自动化率 (466−3)/466 ≈ 99.4%', 'G = 时间占比（>90%）≠ MFU = 算力利用率（55.2%）'],
  ];
  anchors.forEach(([name, l1, l2], i) => {
    const x = 36 + i * 216;
    body.push(gradCard(UID, 'note', x, 348, 200, 66, '#cbb98d'));
    body.push(cap(x + 14, 368, name, { size: 9.5, weight: '650' }));
    body.push(cap(x + 14, 386, l1, { size: 7.5 }));
    body.push(cap(x + 14, 400, l2, { size: 7.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(36, 436, '备机池容量与恢复 SLO 见 §5；fleet goodput 聚合（多作业、相关故障、fault domain）→ 8.2', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 452, body, { label: 'R 六环分解：检测 15 秒定位 30 秒隔离 60 秒替换 120 秒重载 10 秒重建 60 秒共 295 秒；R 除 MTBF 得 2.95% 对丢失工作 0.39%，比值 7.6 说明 R 主导故障损失，压 R 优于压 T；InPlaceRestart 加本地存档可把 R 压到 60 秒；实测锚 MegaScale Unicron Llama3' }).svg();
}

/* ============================================================
 * 3.4 §8（afterHeading）— 自动对人工：68 min 与 4.9 min
 * ============================================================ */
function autoVsManual() {
  const UID = 'c3r';
  const body = [];
  body.push(gradDefs(UID, [['hang', '#c4503f', '#a83228'], ['resub', '#cbb98d', '#b3a077'], ['env', '#aebcd2', '#9fb0c6'], ['recomp', '#c9c4b8', '#b8b3a7'], ['auto', '#a9bfa9', '#8fae8f'], ['note', '#fbf7ef', '#f4ecdd'], ['g', '#ecf2ec', '#dfe9df'], ['mfu', '#eef1f4', '#e2e7ec']]));

  body.push(cap(36, 28, '自动与人工两条路径：68 min 对 4.9 min，差主要在检测环', { size: 12.5, color: 'var(--ink-soft)' }));

  // 同一分钟轴
  const X0 = 160, S = 500 / 70;
  body.push(cap(150, 92, 'Unicron 人工恢复', { size: 9.5, anchor: 'end', weight: '650' }));
  const man = [[30, 'hang', 'hang 检测 30'], [9, 'resub', 'resubmit 9'], [14, 'env', 'env/CUDA 14'], [15, 'recomp', 'recompute 15']];
  let cx = X0;
  man.forEach(([v, g, lab], i) => {
    const w = v * S;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="${cx.toFixed(1)}" y="78" width="${w.toFixed(1)}" height="22" rx="2" fill="url(#${UID}-${g})" opacity="${i === 3 ? 0.6 : 1}"/>`);
    body.push(cap(cx + w / 2, 93, lab, { size: 8, anchor: 'middle', color: i === 0 ? 'var(--paper-raised)' : undefined }));
    cx += w;
  });
  body.push(cap(cx + 8, 93, '68 min', { mono: true, size: 10, weight: '650', color: 'var(--seal-deep)' }));

  body.push(cap(150, 140, '本章教学自动路径', { size: 9.5, anchor: 'end', weight: '650' }));
  body.push(`<rect class="sig-bar" style="--i:0.8" x="${X0}" y="126" width="${(4.9 * S).toFixed(1)}" height="22" rx="2" fill="url(#${UID}-auto)"/>`);
  body.push(cap(X0 + 4.9 * S + 8, 141, '295 s ≈ 4.9 min（六环分解见 §7）', { mono: true, size: 9.5, color: 'var(--ink-soft)' }));

  body.push(`<line class="dia-edge strong" x1="${X0}" y1="160" x2="${X0 + 500}" y2="160"/>`);
  [0, 10, 20, 30, 40, 50, 60, 70].forEach((m) => {
    body.push(`<line class="dia-edge" x1="${X0 + m * S}" y1="155" x2="${X0 + m * S}" y2="165"/>`);
    body.push(cap(X0 + m * S, 178, String(m), { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  });
  body.push(cap(X0 + 500, 192, '分钟（两条同一比例）', { size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
  body.push(cap(36, 210, 'recompute 15 min 是丢失工作重算（T/2），不属纯 R；人工「检测 30 min」对自动 poll 的秒级 —— 自动化把检测环从分钟压到秒', { size: 9 }));

  // 两份论文关键数字
  body.push(gradCard(UID, 'note', 36, 224, 316, 96, '#cbb98d'));
  body.push(cap(52, 246, 'MegaScale [B]：自动路径', { size: 11, weight: '650' }));
  body.push(cap(52, 264, '>90% 异常被自动检测、定位、恢复', { size: 9 }));
  body.push(cap(52, 280, '检测+诊断 <10 min · 追平 <15 min', { size: 9 }));
  body.push(cap(52, 296, '175B @12,288 GPU 达 55.2% MFU（1.34×）', { size: 9 }));
  body.push(cap(52, 312, 'straggler 约 0.5% 机器显著慢', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'note', 368, 224, 316, 96, '#cbb98d'));
  body.push(cap(384, 246, 'Unicron [B]：人工代价', { size: 11, weight: '650' }));
  body.push(cap(384, 264, 'top 5% 资源密集任务异常终止率 43.4%', { size: 9 }));
  body.push(cap(384, 280, 'transient faults 占 73% · hardware 中 37% 需 drainage', { size: 8.5 }));
  body.push(cap(384, 296, '128-GPU 集群训练效率最高提升 1.9×', { size: 9 }));
  body.push(cap(384, 312, '「仅 2% downtime 可致 3 倍以上吞吐损失」', { size: 8.5, color: 'var(--seal-deep)' }));

  // goodput vs MFU
  body.push(gradCard(UID, 'g', 36, 336, 316, 62, '#a9bfa9'));
  body.push(dual(36, 336, 316, 'goodput G = 有效训练时间占比', 'MegaScale / Llama3 / ByteCheckpoint 的 ETTR', '>90%', '要求 R 小、中断少', { tsize: 11 }));
  body.push(gradCard(UID, 'mfu', 368, 336, 316, 62, '#aebcd2'));
  body.push(dual(368, 336, 316, 'MFU = 算力利用率', '实际 FLOPs / 峰值 FLOPs（training 4.4 §5）', '55.2%', 'MFU 高但频繁重启，G 仍低', { tsize: 11 }));

  body.push(sealBox(36, 414, 648, 26, ['两个维度不可混：时间占比与算力利用率各管一件事；fleet goodput 聚合（多作业/相关故障/fault domain）→ 8.2'], { size: 9 }));
  body.push(cap(36, 460, 'Llama3 自动化率 (466−3)/466 ≈ 99.4%，与 MegaScale >90% 自动恢复按同一算法互证', { size: 9, color: 'var(--ink-faint)' }));

  return scene(720, 476, body, { label: '自动与人工恢复对照：同一分钟轴上 Unicron 人工 68 分钟分为 hang 检测 30 resubmit 9 env/CUDA 重建 14 recompute 15，本章教学自动路径 295 秒约 4.9 分钟；MegaScale 大于 90% 自动恢复 55.2% MFU，Unicron top5% 任务 43.4% 异常终止；goodput 时间占比大于 90% 与 MFU 算力利用率 55.2% 是两个维度' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    replacesBlock: 0,
    title: 'v2 五层编译链：一份 yaml 怎么变成 16 个进程（PET_* 注入）',
    svg: trainJobCompileChain,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    afterHeading: /^## 4\. /,
    title: '重试额度 b=3 值多少 GPU 时间：OnFailure / ExitCode / Never 三档',
    svg: retryCostBudget,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    afterHeading: /^## 5\. /,
    title: 'JobSet 五动作 × 三档重建时序 × 维护驱逐联动（alpha gate 默认关）',
    svg: jobsetPrimitives,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    afterHeading: /^## 6\. /,
    title: '预算传播：同一条事件流，作业活到第 9 个还是第 4 个',
    svg: failurePolicyBudget,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/01-training-operator-jobset',
    afterHeading: /^## 7\. /,
    title: 'gang 注入三路径：minMember 数 Pod 不数 rank，minResources 都 16 GPU',
    svg: gangInjection,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    replacesBlock: 0,
    title: 'torch elastic 三层结构：平台管节点 / agent 管进程 / rendezvous 管名单',
    svg: elasticThreeLayer,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    afterHeading: /^## 4\. /,
    title: '重建时间 48.6 s 对 113.6 s：弹性省的是存量 Pod 不重建（界 ≥65 s）',
    svg: rendezvousRebuild,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    afterHeading: /^## 5\. /,
    title: 'K8S 弹性四条路径与一个断层：v2 尚不支持（torch.go:135 TODO）',
    svg: elasticFourPaths,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/02-elastic-training-orchestration',
    afterHeading: /^## 6\. /,
    title: '配额/准入/占用三个数 + break-even：k*=13.6 次/h，每 60 s 伸缩净亏',
    svg: elasticResourceBreakEven,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    afterHeading: /^## 2\. /,
    title: '一份存档 5.7 TB：只有 GPU 可见的 δ0 进最优间隔（24.0 → 73.2 GB/s）',
    svg: ckptBytesInterval,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    replacesBlock: 0,
    title: '存储路径逐跳：D2H 7 ms / NIC 56 ms / 存储 2.8 s（共享瓶颈跳）',
    svg: ckptStoragePath,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    afterHeading: /^## 5\. /,
    title: '并发争用窗口：W ≤ τ 可持续，J*≈27.3（27 份可持续、28 份发散）',
    svg: ckptContentionWindow,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    afterHeading: /^## 6\. /,
    title: '存储拓扑：checkpoint 写多读少，CRAQ 读扩展红利闲置',
    svg: ckptStorageTopology,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/03-checkpoint-orchestration',
    replacesBlock: 1,
    title: '续训编排：failurePolicy→restartStrategy→gang→读档→续训',
    svg: ckptResumePipeline,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    replacesBlock: 0,
    title: 'NVSentinel 全链：采集→判定隔离（熔断 5min/50%）→排空→修复→回服务',
    svg: nvSentinelPipeline,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    afterHeading: /^## 5\. /,
    title: '备机池：期望占用线性，SLO 分位数含 √Λ 余量（备 6 台仍 11.1% 不够）',
    svg: sparePoolPoisson,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    afterHeading: /^## 7\. /,
    title: 'R 六环 295 s：R 主导故障损失（2.95% 对 0.39%，比值 7.6）',
    svg: recoverySixRings,
  },
  {
    dim: 'cluster',
    slug: '03-training-orchestration/04-fault-detection-recovery-orchestration',
    afterHeading: /^## 8\. /,
    title: '自动对人工：68 min 与 4.9 min；goodput ≠ MFU',
    svg: autoVsManual,
  },
];

