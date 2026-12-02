// training Part 8（08-rl-math）场景图：替换各章无语言围栏 ASCII 块 + 主要节签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言参考试点 gpu-p02.mjs / training-part06.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_ID（Chapter.astro / fig-check 注入 defs），不自建 per-scene defs。
// 所有 pulse begin < 3.5s（fig-check 截图时刻语义完整）；reduced-motion 由 CSS 复位静态终态。
// 数字与机制措辞全部来自章节原文（8.1–8.5）。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 手工路径上的缓动脉冲（spline 配速：端点慢中段快）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 4.2 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" calcMode="spline" keyPoints="0;1" keyTimes="0;1" keySplines="0.42 0 0.58 1" path="${d}"/>` +
  `</circle>`;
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

// 卡内左对齐标题 + 副标
const cardText = (body, x, y, title, sub, ts = 10.5, ss = 8.5, titleColor = 'var(--ink)', monoTitle = false) => {
  body.push(cap(x, y, title, { size: ts, weight: 650, color: titleColor, mono: monoTitle }));
  if (sub) body.push(cap(x, y + 15, sub, { size: ss, color: titleColor === 'var(--paper-raised)' ? 'var(--paper-raised)' : 'var(--ink-faint)', mono: monoTitle }));
};

// 朱砂 callout 条
const sealNote = (body, x, y, w, text, h = 26) => {
  body.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(x + 12, y + h / 2 + 4, text, { size: 10, color: 'var(--seal-deep)' }));
};
// 纸面沉底公式条
const formulaBar = (body, x, y, w, text, h = 26) => {
  body.push(`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--paper-sunk)" stroke="var(--rule)"/>`);
  body.push(cap(x + 12, y + h / 2 + 4, text, { mono: true, size: 10.5, weight: 650 }));
};

/* ============================================================
 * 8.1 §2.2（block 0）— LLM-as-MDP 状态链
 * ============================================================ */
function mdpChain() {
  const UID = 'p8a';
  const body = [];
  body.push(gradDefs(UID, [['st', '#f7edde', '#f0e1c8'], ['rm', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'LLM 就是一个 MDP：状态 = prompt + 已生成前缀，每步只拼接一个 token；奖励只在末端给，途中全是 0', { size: 12, color: 'var(--ink-soft)' }));

  // 状态链（渐变卡 + 缓动脉冲）
  const states = [
    [36, 70, 's₀ = x', 'prompt'],
    [176, 96, 's₁ = (x, y₁)', '加一个 token'],
    [330, 120, 's₂ = (x, y₁, y₂)', '再加一个'],
    [560, 110, 's_T = (x, y)', '完整回答'],
  ];
  states.forEach(([x, w, t, s]) => {
    body.push(gradCard(UID, 'st', x, 64, w, 50, '#cbb98d'));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="86" text-anchor="middle" font-size="11.5">${t}</text>`);
    body.push(`<text class="dia-sub" x="${x + w / 2}" y="103" text-anchor="middle" font-size="8.5">${s}</text>`);
  });
  body.push(edge([106, 89], [176, 89], { pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(176, 89, 1, 0));
  body.push(edge([272, 89], [330, 89], { pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(330, 89, 1, 0));
  body.push(edge([450, 89], [500, 89], { uid: UID, eid: 2, arrow: false }));
  body.push(cap(475, 93, '⋯', { mono: true, size: 15, anchor: 'middle' }));
  body.push(edge([500, 89], [560, 89], { pulse: true, dur: 1.6, delay: 0.6, uid: UID, eid: 3 }));
  body.push(arrowHead(560, 89, 1, 0));
  body.push(cap(141, 56, 'a₀ = y₁', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(301, 56, 'a₁ = y₂', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(141, 132, 'r₀ = 0', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(301, 132, 'r₁ = 0', { mono: true, size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(475, 132, '途中 r = 0', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  // 末端奖励黑盒
  body.push(gradCard(UID, 'rm', 524, 168, 180, 52, '#cf9d92'));
  body.push(`<text class="dia-title dia-mono" x="614" y="190" text-anchor="middle" font-size="12.5">R(x, y)</text>`);
  body.push(`<text class="dia-sub" x="614" y="207" text-anchor="middle" font-size="9">RM / verifier · 不可微黑盒</text>`);
  body.push(`<path class="dia-edge strong" d="M614 114 V168"/>`);
  body.push(easePulse('M614 114 V168', 0.9, 1.6));
  body.push(arrowHead(614, 168, 0, 1));
  body.push(cap(606, 146, 'r_{T−1} = R(x, y)', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'panel', 36, 168, 460, 52, '#cbb98d'));
  body.push(cap(52, 190, 'π_θ(·|s_t) = LM 在位置 t 的 softmax 输出', { mono: true, size: 10 }));
  body.push(cap(52, 207, '转移 P = 确定性拼接（概率 1）· γ 惯例取 1', { mono: true, size: 10 }));

  body.push(cap(36, 248, '环境没有未知动力学：全部随机性由 π_θ 自己携带，「探索」就是采样温度下的 token 抽样', { size: 10.5 }));
  body.push(cap(36, 266, 'token 级与序列级（contextual bandit）两种粒度经链式分解严格等价 —— 无 per-token baseline 时梯度估计完全相同（§7.2）', { size: 10.5 }));
  sealNote(body, 36, 280, 648, '奖励集中在末端 ⇒ 因果引理变成空操作；per-token credit 的唯一工具是 per-token baseline（§7.2）');

  return scene(720, 320, body, { label: 'LLM 作为 MDP：状态链逐 token 生长，途中奖励为零，末端由 reward model 或 verifier 给出不可微标量奖励' }).svg();
}

/* ============================================================
 * 8.1 §3（afterHeading）— log-derivative trick 三步
 * ============================================================ */
function logDerivTrick() {
  const UID = 'p8b';
  const body = [];
  body.push(gradDefs(UID, [['s1', '#f7edde', '#f0e1c8'], ['s2', '#eef1f4', '#e2e7ec'], ['s3', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, 'log-derivative trick 三步：把「对采样分布求导」变成「在分布下采样加权」，环境项被清零', { size: 12, color: 'var(--ink-soft)' }));

  const steps = [
    ['s1', 36, '① 梯度穿过求和', '∇J = Σ_τ ∇p_θ(τ)·R(τ)', '式 (4)'],
    ['s2', 250, '② ∇p = p·∇log p', '∇J = E[R·∇log p_θ(τ)]', '式 (5)'],
    ['s3', 464, '③ 展开 log p，环境项清零', '∇J = E[R·Σ_t ∇log π_θ]', '式 (7)(9)'],
  ];
  steps.forEach(([g, x, t, f, tag]) => {
    body.push(gradCard(UID, g, x, 60, 200, 84, g === 's3' ? '#a9bfa9' : g === 's2' ? '#aebcd2' : '#cbb98d'));
    body.push(cap(x + 14, 84, t, { size: 11, weight: 650 }));
    body.push(cap(x + 14, 108, f, { mono: true, size: 9.5 }));
    body.push(cap(x + 14, 130, tag, { mono: true, size: 9, color: 'var(--ink-faint)' }));
  });
  body.push(edge([236, 102], [250, 102], { pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 0 }));
  body.push(arrowHead(250, 102, 1, 0));
  body.push(edge([450, 102], [464, 102], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 1 }));
  body.push(arrowHead(464, 102, 1, 0));

  formulaBar(body, 36, 168, 648, '关键恒等式：∇_θ p_θ(τ) = p_θ(τ)·∇_θ log p_θ(τ) —— 一个代数变形打开采样估计的大门');
  body.push(cap(36, 216, '式 (7) 的工程含义：环境转移 P 与初始分布 p₀ 既不需要知道、也不需要可微 —— 这就是 model-free 的来源', { size: 10.5 }));
  body.push(cap(36, 234, '对 LLM 字面成立：P 是确定性拼接、p₀ 是 prompt 分布，两者本就与 θ 无关', { size: 10.5 }));
  sealNote(body, 36, 248, 648, 'score 零均值 E[∇log π] = 0（式 8）—— baseline 合法性与方差分解都从这一条长出来');

  return scene(720, 288, body, { label: 'log-derivative trick 三步：梯度穿过求和、对数导数恒等式、展开轨迹分布把环境项清零，得到 score 加权的采样期望' }).svg();
}

/* ============================================================
 * 8.1 §5.2（afterHeading）— 最优 baseline 三动作算例
 * ============================================================ */
function optimalBaseline() {
  const UID = 'p8c';
  const body = [];
  body.push(gradDefs(UID, [['act', '#f7edde', '#f0e1c8'], ['b0', '#c9c4b8', '#b3ada0'], ['bs', '#c4503f', '#a83228'], ['bv', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, '最优 baseline 不是 V：按 score 范数平方加权，方差压得更狠（单状态三动作算例）', { size: 12, color: 'var(--ink-soft)' }));

  // 三动作芯片
  const acts = [['a₁', 'π=0.5', 'Q=3', 'g=1'], ['a₂', 'π=0.25', 'Q=1', 'g=0'], ['a₃', 'π=0.25', 'Q=0', 'g=−2']];
  acts.forEach(([n, p, q, g], i) => {
    const x = 36 + i * 150;
    body.push(gradCard(UID, 'act', x, 56, 138, 60, '#cbb98d'));
    body.push(cap(x + 12, 76, n, { size: 11, weight: 650 }));
    body.push(cap(x + 12, 94, `${p} · ${q}`, { mono: true, size: 9 }));
    body.push(cap(x + 12, 108, `score ${g}`, { mono: true, size: 9, color: 'var(--ink-faint)' }));
  });
  body.push(cap(500, 80, 'V^π = 1.75', { mono: true, size: 11, weight: 650 }));
  body.push(cap(500, 98, 'b* = E[g²Q]/E[g²]', { mono: true, size: 9.5 }));
  body.push(cap(500, 112, '= 1.5/1.5 = 1', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  // 方差条（条宽 ∝ 方差，unit 130px）
  body.push(cap(36, 148, '估计器方差（条宽 ∝ 方差，均值恒为 1.5 与 b 无关）：', { size: 10.5 }));
  const rows = [['b = 0', 2.25, 'b0', false], ['b* = 1', 0.75, 'bs', true], ['b = V = 1.75', 1.59, 'bv', false]];
  rows.forEach(([lab, v, g, hot], i) => {
    const y = 162 + i * 30;
    body.push(cap(150, y + 12, lab, { mono: true, size: 9.5, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="160" y="${y}" width="${(v * 130).toFixed(1)}" height="16" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(160 + v * 130 + 8, y + 12, `Var = ${v}`, { mono: true, size: 9.5, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: hot ? 650 : 400 }));
  });

  sealNote(body, 36, 262, 648, '分歧机制：score 幅度最大的动作（|g|=2 的 a₃）恰好 Q 最低 —— 范数加权与等权平均就此分道扬镳');
  body.push(cap(36, 306, 'b* 把方差从 2.25 压到 0.75（3 倍），V 只压到 1.59。工程通行两档：常数 baseline（回报移动平均）或学一个 V（8.2 actor-critic）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 322, body, { label: '最优 baseline 三动作算例：π=(0.5,0.25,0.25)、Q=(3,1,0)、g=(1,0,-2)，b*=1 把方差压到 0.75，优于 V=1.75 的 1.59 与 b=0 的 2.25' }).svg();
}

/* ============================================================
 * 8.1 §7.1（afterHeading）— 噪声地板随 T 线性 + baseline 砍 μ_R²
 * ============================================================ */
function noiseFloor() {
  const UID = 'p8d';
  const body = [];
  body.push(gradDefs(UID, [['mu', '#c9c4b8', '#b3ada0'], ['sig', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '单样本噪声地板随序列长度 T 线性涨；常数 baseline 一刀砍掉 μ_R² 项（二值奖励 p=0.9）', { size: 12, color: 'var(--ink-soft)' }));

  formulaBar(body, 36, 52, 648, 'Var(ĝ) = T·σ²·(σ_R² + μ_R²) —— T 个零均值 score 各携一份方差，共享同一个 R 把它们同相放大');

  // 噪声系数条（条宽 ∝ 系数，unit 400px）
  body.push(cap(36, 104, '噪声系数（×Tσ²）：p=0.9 时 μ_R²=0.81、σ_R²=0.09', { size: 10.5 }));
  body.push(cap(150, 127, '无 baseline', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="116" width="${0.81 * 400}" height="16" rx="3" fill="url(#${UID}-mu)"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.15" x="${160 + 0.81 * 400}" y="116" width="${0.09 * 400}" height="16" rx="3" fill="url(#${UID}-sig)"/>`);
  body.push(cap(160 + 0.90 * 400 + 8, 128, '0.90', { mono: true, size: 9.5 }));
  body.push(cap(160 + 0.81 * 400 / 2, 128, 'μ_R²=0.81', { mono: true, size: 8, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(150, 157, '有 baseline', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.3" x="160" y="146" width="${0.09 * 400}" height="16" rx="3" fill="url(#${UID}-sig)"/>`);
  body.push(cap(160 + 0.09 * 400 + 8, 158, '0.09（砍掉 0.81，差一个数量级）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 196, '常数 baseline b=μ_R 恰好杀掉 μ_R² 项；剩下的 σ_R² 只有两个去处：', { size: 10.5 }));
  body.push(gradCard(UID, 'panel', 36, 208, 316, 52, '#cbb98d'));
  body.push(cap(52, 230, '① 状态依赖 baseline V(s_t)', { size: 10.5, weight: 650 }));
  body.push(cap(52, 248, '减掉「从 s_t 就能预言的那部分 R」（8.2）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'panel', 368, 208, 316, 52, '#cbb98d'));
  body.push(cap(384, 230, '② 加大 batch', { size: 10.5, weight: 650 }));
  body.push(cap(384, 248, 'N_traj 条独立轨迹平均，方差整除 N_traj', { size: 9, color: 'var(--ink-faint)' }));

  sealNote(body, 36, 274, 648, '长链推理 T 上千 ⇒ 单样本估计天然更吵，这是结构性结论不是实现问题；所需 N_traj 随 T 线性涨（§7.3）');

  return scene(720, 314, body, { label: '噪声地板 Var=Tσ²(σ_R²+μ_R²)：p=0.9 时系数 0.90，常数 baseline 砍掉 μ_R²=0.81 剩 0.09，差一个数量级' }).svg();
}

/* ============================================================
 * 8.2 §6.1（block 0）— actor-critic 联合 loss 数据流
 * ============================================================ */
function actorCritic() {
  const UID = 'p8e';
  const body = [];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };
  body.push(gradDefs(UID, [['roll', '#f7edde', '#f0e1c8'], ['cri', '#eef1f4', '#e2e7ec'], ['op', '#f0f0f4', '#e4e4ea'], ['adv', '#f8ebe6', '#f1d8cf'], ['lv', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '联合 loss 数据流（式 15）：δ 反向递推成 Â，分流进价值损失与策略损失 —— 一次 backward 同更 θ 与 φ', { size: 12, color: 'var(--ink-soft)' }));

  const roll = add(node({ id: 'roll', x: 36, y: 56, w: 180, h: 58, role: 'data', title: 'rollout（当前 π_θ）', titleSize: 12, sub: 'N_traj 条 · s/a/r/done', subSize: 9 }));
  const critic = add(node({ id: 'critic', x: 36, y: 168, w: 180, h: 54, role: 'proj', title: 'critic 前向 V_φ(s_t)', titleSize: 11.5, sub: '逐帧估值', subSize: 9 }));
  const dt = add(node({ id: 'dt', x: 268, y: 100, w: 210, h: 54, role: 'op', title: 'δ_t = r_t + γV(s_{t+1}) − V(s_t)', mono: true, titleSize: 9.5 }));
  const ah = add(node({ id: 'ah', x: 524, y: 100, w: 180, h: 54, role: 'attn', title: 'Â_t = Σ_l (γλ)^l δ_{t+l}', mono: true, titleSize: 10.5, sub: '反向递推（自末端往 t）', subSize: 9 }));
  const lv = add(node({ id: 'lv', x: 268, y: 232, w: 210, h: 54, role: 'norm', title: 'L_V = (V_φ(s_t) − R̂_t)²', mono: true, titleSize: 10.5, sub: 'R̂_t = Â_t + V(s_t)（冻结）', subSize: 9 }));
  const lpg = add(node({ id: 'lpg', x: 524, y: 232, w: 180, h: 54, role: 'attn', title: 'L_pg = −log π_θ·Â_t − c_e·H', mono: true, titleSize: 9.5, sub: '熵奖励维持探索（8.1 §3.1）', subSize: 9 }));

  body.push(edge(roll, critic, { nodes, portFrom: roll.bottom, portTo: critic.top, pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 0 }));
  body.push(edge(roll, dt, { nodes, portFrom: roll.right, portTo: [268, 114], pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 1 }));
  body.push(edge(critic, dt, { nodes, portFrom: critic.right, portTo: [268, 140], pulse: true, dur: 2.0, delay: 0.45, uid: UID, eid: 2 }));
  body.push(edge(dt, ah, { nodes, pulse: true, dur: 2.0, delay: 0.7, uid: UID, eid: 3, strong: true }));
  body.push(cap(500, 92, '逆序', { size: 9, anchor: 'middle' }));
  body.push(`<path class="dia-edge" d="M614 154 V196 H373 V232"/>`);
  body.push(pathPulse('M614 154 V196 H373 V232', { dur: 2.2, delay: 1.0, r: 3.6 }));
  body.push(cap(494, 192, 'R̂_t = Â_t + V(s_t)', { mono: true, size: 9, anchor: 'middle' }));
  body.push(edge(ah, lpg, { nodes, portFrom: [640, 154], portTo: lpg.top, pulse: true, dur: 2.0, delay: 0.9, uid: UID, eid: 4 }));

  body.push(`<path class="dia-edge" d="M373 286 V306"/>`);
  body.push(`<path class="dia-edge" d="M614 286 V306"/>`);
  body.push(`<rect x="268" y="306" width="436" height="28" rx="14" fill="var(--paper)" stroke="var(--ink-soft)" stroke-width="1.2"/>`);
  body.push(cap(486, 325, '一次 backward 同更 θ 与 φ', { size: 11, anchor: 'middle', weight: 600, color: 'var(--ink)' }));
  body.push(pathPulse('M373 288 V314 H486', { dur: 1.4, delay: 1.4, r: 3.2 }));
  body.push(pathPulse('M614 288 V314 H486', { dur: 1.4, delay: 1.55, r: 3.2 }));

  return scene(720, 348, body, { label: 'actor-critic 联合 loss：rollout 经 critic 估值算 δ，反向递推成 Â，分流进价值损失与策略梯度损失，一次反向同更两塔' }).svg();
}

/* ============================================================
 * 8.2 §4（afterHeading）— δ 无偏引理：两步 MDP 数值对照
 * ============================================================ */
function deltaUnbiased() {
  const UID = 'p8f';
  const body = [];
  body.push(gradDefs(UID, [['st', '#f7edde', '#f0e1c8'], ['mc', '#f8ebe6', '#f1d8cf'], ['td', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '一步残差 δ 就是 advantage 的一步无偏估计：bootstrap 把下游噪声与本步 credit 分开（两步 MDP）', { size: 12, color: 'var(--ink-soft)' }));

  // 两步树
  body.push(gradCard(UID, 'st', 36, 60, 96, 44, '#cbb98d'));
  body.push(cap(84, 80, 's₀', { mono: true, size: 12, anchor: 'middle', weight: 650 }));
  body.push(cap(84, 96, 'V=0.5', { mono: true, size: 9, anchor: 'middle' }));
  body.push(gradCard(UID, 'st', 200, 52, 110, 40, '#cbb98d'));
  body.push(cap(255, 70, 's₁(L)', { mono: true, size: 11, anchor: 'middle', weight: 650 }));
  body.push(cap(255, 85, 'V=0.8', { mono: true, size: 9, anchor: 'middle' }));
  body.push(gradCard(UID, 'st', 200, 104, 110, 40, '#cbb98d'));
  body.push(cap(255, 122, 's₁(R)', { mono: true, size: 11, anchor: 'middle', weight: 650 }));
  body.push(cap(255, 137, 'V=0.2', { mono: true, size: 9, anchor: 'middle' }));
  body.push(edge([132, 76], [200, 72], { pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 0 }));
  body.push(arrowHead(200, 72, 1, 0));
  body.push(edge([132, 88], [200, 124], { pulse: true, dur: 1.6, delay: 0.3, uid: UID, eid: 1 }));
  body.push(arrowHead(200, 124, 1, 0));
  body.push(cap(166, 62, 'L · 0.5', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(166, 116, 'R · 0.5', { mono: true, size: 8.5, anchor: 'middle' }));
  body.push(cap(324, 72, 'R~Bern(0.8)', { mono: true, size: 9 }));
  body.push(cap(324, 124, 'R~Bern(0.2)', { mono: true, size: 9 }));
  body.push(cap(36, 162, '末端奖励只在最后给；看 a₀=L 这一步的 credit', { size: 9.5, color: 'var(--ink-faint)' }));

  // MC vs TD 对照面板
  body.push(gradCard(UID, 'mc', 36, 178, 316, 96, '#cf9d92'));
  body.push(cap(52, 200, 'Monte Carlo：R − 0.5', { size: 11, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(52, 220, '取值 {0.5, −0.5}，二阶矩 0.25', { mono: true, size: 9.5 }));
  body.push(cap(52, 238, '八成把握的好结局，仍有两成样本', { size: 9 }));
  body.push(cap(52, 254, '（R=0，概率 0.2）给出负权重', { size: 9 }));
  body.push(gradCard(UID, 'td', 368, 178, 316, 96, '#a9bfa9'));
  body.push(cap(384, 200, 'TD 残差：δ₀ = 0.8 − 0.5 = 0.3', { size: 11, weight: 650 }));
  body.push(cap(384, 220, '逐样本恒等，方差为零', { mono: true, size: 9.5 }));
  body.push(cap(384, 238, '末端 Bernoulli 噪声整个吸收进', { size: 9 }));
  body.push(cap(384, 254, '第 1 步残差 δ₁ = R − 0.8（零均值）', { size: 9 }));

  sealNote(body, 36, 288, 648, 'V 精确时 δ 条件无偏（式 8）；V 不准时偏差随误差线性进入 —— λ 越大，越多下游噪声混进本步 credit，分离越粗');

  return scene(720, 328, body, { label: 'δ 无偏引理两步 MDP：Monte Carlo 给 R-0.5 含两成负权重方差 0.25，TD 残差 δ0=0.3 方差为零，末端噪声吸收进 δ1' }).svg();
}

/* ============================================================
 * 8.2 §5.2（afterHeading）— GAE λ 偏差-方差旋钮
 * ============================================================ */
function gaeLambda() {
  const UID = 'p8g';
  const body = [];
  body.push(gradDefs(UID, [['bias', '#c4503f', '#a83228'], ['win', '#cbb98d', '#b3a077'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'λ 是偏差-方差旋钮：推向 1 偏差降、方差升（γ=0.99；上排条宽 ∝ 偏差因子，下排 ∝ 窗长步数）', { size: 12, color: 'var(--ink-soft)' }));

  formulaBar(body, 36, 52, 648, 'Â_t = Σ_l (γλ)^l δ_{t+l}；偏差因子 γ(1−λ)/(1−γλ)，有效窗长 ~1/(1−γλ)');

  // 四列 λ
  const cols = [
    ['λ=0', 0.99, 1, '纯 bootstrap'],
    ['λ=0.9', 0.91, 9, ''],
    ['λ=0.95', 0.83, 17, '默认'],
    ['λ→1', 0.0, 100, 'Monte Carlo'],
  ];
  cols.forEach(([lab, bias, win, note], i) => {
    const x = 60 + i * 160;
    body.push(cap(x + 55, 104, lab, { mono: true, size: 11, anchor: 'middle', weight: 650 }));
    if (note) body.push(cap(x + 55, 120, note, { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
    // 偏差条（unit 90px）
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="${x}" y="132" width="${Math.max(2, bias * 90).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-bias)"/>`);
    body.push(cap(x + 55, 160, bias === 0 ? '偏差 →0' : `偏差 ${bias}`, { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
    // 窗长条（unit 1.4px/步，100→140；λ→1 真值 1/(1−γ)=100 步，γ=0.99，不再截断）
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.15).toFixed(2)}" x="${x}" y="176" width="${Math.max(2, win * 1.4).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-win)"/>`);
    body.push(cap(x + 55, 204, win >= 100 ? '窗长→100 步' : `窗长 ${win} 步`, { mono: true, size: 8.5, anchor: 'middle' }));
  });
  body.push(cap(36, 232, '上排：PG 相关偏差因子（λ=0 时 γ，λ→1 趋于 0）；下排：残差求和的有效窗长', { size: 9.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'panel', 36, 246, 648, 44, '#cbb98d'));
  body.push(cap(52, 266, 'V 精确时：对任意 λ 条件无偏 —— λ 此时是纯粹的方差旋钮', { size: 10.5, weight: 650 }));
  body.push(cap(52, 282, 'V 不准时：λ 不是免检牌，sup 范数界是悲观估计，真实偏差通常远小于此界', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 304, body, { label: 'GAE λ 旋钮：γ=0.99 下偏差因子随 λ 从 0.99 降到 0，有效窗长从 1 步升到 100 步；V 精确时任意 λ 条件无偏' }).svg();
}

/* ============================================================
 * 8.3 §3（block 0）— PPO clip 目标分段函数双图
 * ============================================================ */
function ppoClip() {
  const UID = 'p8h';
  const body = [];
  body.push(gradDefs(UID, [['pos', '#fbf7ef', '#f4ecdd'], ['neg', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'clip 目标的分段图像（A=±2，ε=0.2）：界内线性、界外平台 —— 平台恰好截掉「继续走远」的全部收益', { size: 12, color: 'var(--ink-soft)' }));

  /* 左：A>0 */
  body.push(gradCard(UID, 'pos', 16, 48, 336, 218, '#cbb98d'));
  body.push(cap(32, 70, 'A > 0：L = 2·min(r, 1.2)', { mono: true, size: 10.5, weight: 650 }));
  const X1 = (r) => 56 + (r / 1.5) * 270;
  const Y1 = (L) => 226 - (L / 2.4) * 146;
  body.push(`<line class="dia-edge strong" x1="56" y1="226" x2="336" y2="226"/>`);
  body.push(`<line class="dia-edge" x1="56" y1="80" x2="56" y2="226"/>`);
  const lin1 = `M${X1(0)} ${Y1(0)} L${X1(0.5)} ${Y1(1.0)} L${X1(0.8)} ${Y1(1.6)} L${X1(1.0)} ${Y1(2.0)} L${X1(1.2)} ${Y1(2.4)}`;
  const flat1 = `M${X1(1.2)} ${Y1(2.4)} L${X1(1.5)} ${Y1(2.4)}`;
  body.push(`<path d="${lin1}" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/>`);
  body.push(`<path d="${flat1}" fill="none" stroke="var(--seal)" stroke-width="3" stroke-linecap="round"/>`);
  body.push(pathPulse(lin1, { dur: 2.4, delay: 0.2, r: 3.6 }));
  [[0.5, 1.0], [0.8, 1.6], [1.0, 2.0]].forEach(([r, L], i) =>
    body.push(`<circle class="sig-cell" style="--i:${(0.2 + i * 0.2).toFixed(1)}" cx="${X1(r)}" cy="${Y1(L)}" r="3" fill="var(--ink)"/>`));
  body.push(`<circle class="sig-cell" style="--i:0.9" cx="${X1(1.2)}" cy="${Y1(2.4)}" r="4.5" fill="var(--seal)"/>`);
  body.push(`<line x1="${X1(1.2)}" y1="${Y1(2.4)}" x2="${X1(1.2)}" y2="226" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  ['0.5', '0.8', '1.0', '1.2'].forEach((s) => body.push(cap(X1(Number(s)), 241, s, { mono: true, size: 9.5, anchor: 'middle' })));
  body.push(cap(336, 241, 'r', { mono: true, size: 10, anchor: 'middle' }));
  ['1.0', '2.0', '2.4'].forEach((s) => body.push(cap(48, Y1(Number(s)) + 3.5, s, { mono: true, size: 9.5, anchor: 'end' })));
  body.push(cap(164, 256, '◄— 有梯度 —►', { size: 9, anchor: 'middle' }));
  body.push(cap(304, 256, '梯度=0', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  /* 右：A<0 */
  body.push(gradCard(UID, 'neg', 368, 48, 336, 218, '#cf9d92'));
  body.push(cap(384, 70, 'A < 0：L = −2·max(r, 0.8)', { mono: true, size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  const X2 = (r) => 408 + (r / 1.5) * 270;
  const Y2 = (L) => 80 + (-L / 3.0) * 146;
  body.push(`<line x1="408" y1="${Y2(0)}" x2="688" y2="${Y2(0)}" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  body.push(`<line class="dia-edge strong" x1="408" y1="226" x2="688" y2="226"/>`);
  body.push(`<line class="dia-edge" x1="408" y1="80" x2="408" y2="226"/>`);
  const flat2 = `M${X2(0)} ${Y2(-1.6)} L${X2(0.8)} ${Y2(-1.6)}`;
  const lin2 = `M${X2(0.8)} ${Y2(-1.6)} L${X2(1.0)} ${Y2(-2.0)} L${X2(1.5)} ${Y2(-3.0)}`;
  body.push(`<path d="${flat2}" fill="none" stroke="var(--seal)" stroke-width="3" stroke-linecap="round"/>`);
  body.push(`<path d="${lin2}" fill="none" stroke="var(--ink)" stroke-width="2.2" stroke-linecap="round"/>`);
  body.push(pathPulse(lin2, { dur: 2.4, delay: 0.6, r: 3.6 }));
  body.push(`<circle class="sig-cell" style="--i:0.9" cx="${X2(0.8)}" cy="${Y2(-1.6)}" r="4.5" fill="var(--seal)"/>`);
  [[1.0, -2.0], [1.5, -3.0]].forEach(([r, L], i) =>
    body.push(`<circle class="sig-cell" style="--i:${(1.1 + i * 0.2).toFixed(1)}" cx="${X2(r)}" cy="${Y2(L)}" r="3" fill="var(--ink)"/>`));
  body.push(`<line x1="${X2(0.8)}" y1="${Y2(-1.6)}" x2="${X2(0.8)}" y2="226" stroke="var(--rule)" stroke-width="1" stroke-dasharray="3 4"/>`);
  ['0.5', '0.8', '1.0'].forEach((s) => body.push(cap(X2(Number(s)), 241, s, { mono: true, size: 9.5, anchor: 'middle' })));
  body.push(cap(688, 241, 'r', { mono: true, size: 10, anchor: 'middle' }));
  body.push(cap(400, Y2(0) + 3.5, '0', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(400, Y2(-1.6) + 3.5, '−1.6', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(400, Y2(-3.0) + 3.5, '−3.0', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(480, 256, '梯度=0', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(620, 256, '◄— 有梯度 —►', { size: 9, anchor: 'middle' }));

  body.push(cap(36, 288, 'A>0 时 min 截上（r>1+ε 出局）、A<0 时 max 截下（r<1−ε 出局）—— 两图梯度区互为镜像；界内走多远由斜率 ±A 决定', { size: 10 }));
  sealNote(body, 36, 300, 648, '回退方向永不截断（撤销提高/撤销压低始终有梯度）：clip 只截单向 —— 与 KL 惩罚对双向偏离对称收费的本质区别');

  return scene(720, 340, body, { label: 'PPO clip 目标：A>0 时超过 1+ε 压平，A<0 时低于 1−ε 压平，平台段梯度为零，回退方向永不截断' }).svg();
}

/* ============================================================
 * 8.3 §5（block 1）— PPO 一轮循环
 * ============================================================ */
function ppoLoop() {
  const UID = 'p8i';
  const body = [];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };
  body.push(gradDefs(UID, [['roll', '#f7edde', '#f0e1c8'], ['gae', '#f0f0f4', '#e4e4ea'], ['upd', '#f8ebe6', '#f1d8cf']]));

  body.push(cap(36, 28, 'PPO 一轮：rollout 与 GAE 的产物全程冻结，更新阶段跑 K 个 epoch 的 minibatch，末了 θ_old ← θ 回环', { size: 12, color: 'var(--ink-soft)' }));

  const roll = add(node({ id: 'roll', x: 36, y: 60, w: 200, h: 50, role: 'data', title: '① rollout（π_old 冻结）', titleSize: 11.5, sub: 'N_env 并行 × T 步', subSize: 9 }));
  body.push(cap(46, 130, '存 (s, a, r, log π_old, V_old, done)', { mono: true, size: 9 }));
  const gae = add(node({ id: 'gae', x: 290, y: 60, w: 170, h: 50, role: 'op', title: '② GAE（8.2）', titleSize: 11.5, sub: 'δ 逆序递推 Â_t', subSize: 9 }));
  body.push(cap(290, 130, 'V_targ = Â + V_old', { mono: true, size: 9 }));
  body.push(cap(290, 145, 'Â / log π_old / V_old 全程冻结', { size: 9, color: 'var(--seal-deep)' }));
  const upd = add(node({ id: 'upd', x: 510, y: 60, w: 180, h: 50, role: 'attn', title: '③ 更新：K epoch', titleSize: 11.5, sub: '打乱切 minibatch → Adam', subSize: 9 }));
  body.push(cap(520, 130, 'L_CLIP + L_VF + 熵（式 10）', { mono: true, size: 9 }));
  body.push(cap(520, 145, '诊断 approx_kl / clipfrac', { size: 9 }));

  body.push(edge(roll, gae, { nodes, pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 0 }));
  body.push(edge(gae, upd, { nodes, pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 1 }));
  body.push(cap(263, 52, '冻结量入更新', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  const back = 'M670 110 V204 H234 V112';
  body.push(`<path class="dia-edge strong" d="${back}"/>`);
  body.push(`<polygon points="234,104 229,114 239,114" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(back, { dur: 3.2, delay: 0.8, r: 4 }));
  body.push(cap(368, 222, 'θ_old ← θ（下一轮 rollout 用新权重重采）', { mono: true, size: 10.5, anchor: 'middle', color: 'var(--ink)' }));

  body.push(cap(36, 258, '冻结纪律：GAE 的输入（V_old、log π_old）与 Â 在 K 个 epoch 全程不变；minibatch 内 Â 做归一化', { size: 10.5 }));
  sealNote(body, 36, 270, 648, 'approx_kl > target_kl ⇒ 提前终止本轮 epoch（可选护栏）；陈旧偏差与 off-policy 校正归 §4');

  return scene(720, 310, body, { label: 'PPO 循环：冻结旧策略采样，GAE 算冻结优势，K 个 epoch minibatch 更新后 θ_old←θ 回环' }).svg();
}

/* ============================================================
 * 8.3 §2（afterHeading）— importance sampling 与数据复用
 * ============================================================ */
function isReuse() {
  const UID = 'p8j';
  const body = [];
  body.push(gradDefs(UID, [['old', '#f7edde', '#f0e1c8'], ['ratio', '#eef1f4', '#e2e7ec'], ['sur', '#ecf2ec', '#dfe9df'], ['bar', '#cbb98d', '#b3a077'], ['seal', '#c4503f', '#a83228']]));

  body.push(cap(36, 28, 'importance sampling：用旧策略的数据估新策略，ratio 只纠动作分布；一批数据复用 K 个 epoch', { size: 12, color: 'var(--ink-soft)' }));

  const cards = [
    ['old', 36, 'π_old 采样', '旧策略采一批轨迹'],
    ['ratio', 250, 'ratio r = π_θ/π_old', '把「动作采自谁」修正掉'],
    ['sur', 464, 'surrogate L', '× Â 加权 → 可采样目标'],
  ];
  cards.forEach(([g, x, t, s]) => {
    body.push(gradCard(UID, g, x, 56, 200, 56, g === 'sur' ? '#a9bfa9' : g === 'ratio' ? '#aebcd2' : '#cbb98d'));
    body.push(cap(x + 14, 80, t, { size: 11, weight: 650, mono: g === 'ratio' }));
    body.push(cap(x + 14, 98, s, { size: 9, color: 'var(--ink-faint)' }));
  });
  body.push(edge([236, 84], [250, 84], { pulse: true, dur: 1.2, delay: 0.2, uid: UID, eid: 0 }));
  body.push(arrowHead(250, 84, 1, 0));
  body.push(edge([450, 84], [464, 84], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 1 }));
  body.push(arrowHead(464, 84, 1, 0));
  body.push(cap(36, 134, '状态分布仍是旧的 ρ_old —— 靠「新旧策略足够近」的假设兜住；IS 只纠动作、不纠状态', { size: 10 }));

  // 复用条（条宽 ∝ 梯度步数，unit 0.9px）
  body.push(cap(36, 162, '数据复用（MuJoCo：T=2048，1M 步约 488 次更新；条宽 ∝ 每批梯度步数）：', { size: 10.5 }));
  body.push(cap(150, 185, 'PPO K=10', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="174" width="${320 * 0.9}" height="16" rx="3" fill="url(#${UID}-bar)"/>`);
  body.push(cap(160 + 320 * 0.9 + 8, 186, '320 步/批（10 epoch × 32 minibatch）', { mono: true, size: 9 }));
  body.push(cap(150, 215, 'on-policy', { mono: true, size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="204" width="${32 * 0.9}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 32 * 0.9 + 8, 216, '32 步/批 —— 同预算只走 1/10 梯度步数', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  sealNote(body, 36, 244, 648, 'IS 方差 E[r²]=1+χ²：卡方随偏离加速增长；序列级 ratio 是逐 token 连乘 ∏r_t，方差随长度指数涨（8.4 §7 GSPO）');

  return scene(720, 284, body, { label: 'importance sampling：旧策略采样经 ratio 修正成 surrogate，只纠动作分布；PPO 每批 320 梯度步对 on-policy 32 步' }).svg();
}

/* ============================================================
 * 8.3 §4.2（afterHeading）— 多 epoch 陈旧偏差
 * ============================================================ */
function staleness() {
  const UID = 'p8k';
  const body = [];
  body.push(gradDefs(UID, [['ok', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf'], ['band', '#f4f0e3', '#ece4d0']]));

  body.push(cap(36, 28, '多 epoch 复用的陈旧偏差：ratio 推过界，样本就沉默（Â=1，ε=0.2）', { size: 12, color: 'var(--ink-soft)' }));

  // ratio 数轴 + clip 带
  const X = (r) => 80 + (r - 0.6) / 1.0 * 560;
  body.push(`<rect x="${X(0.8)}" y="50" width="${X(1.2) - X(0.8)}" height="26" rx="4" fill="url(#${UID}-band)" stroke="#cbb98d" stroke-width="0.8"/>`);
  body.push(cap((X(0.8) + X(1.2)) / 2, 67, 'clip 带 [0.8, 1.2] 内有梯度', { size: 9, anchor: 'middle' }));
  body.push(`<line class="dia-edge strong" x1="80" y1="104" x2="640" y2="104"/>`);
  [0.6, 0.8, 1.0, 1.2, 1.4, 1.6].forEach((r) => {
    body.push(`<line class="dia-edge" x1="${X(r)}" y1="99" x2="${X(r)}" y2="109"/>`);
    body.push(cap(X(r), 124, r.toFixed(1), { mono: true, size: 9, anchor: 'middle' }));
  });
  body.push(cap(648, 108, 'r', { mono: true, size: 10 }));
  // 正常：1.0→1.2
  body.push(`<circle class="sig-cell" style="--i:0.2" cx="${X(1.0)}" cy="104" r="4" fill="var(--ink)"/>`);
  body.push(`<circle class="sig-cell" style="--i:0.5" cx="${X(1.2)}" cy="104" r="4.5" fill="var(--seal)"/>`);
  body.push(edge([X(1.0), 92], [X(1.2), 92], { pulse: true, dur: 1.4, delay: 0.3, uid: UID, eid: 0 }));
  body.push(arrowHead(X(1.2), 92, 1, 0));
  body.push(cap(X(1.1), 86, 'epoch1：1.0→1.2', { mono: true, size: 8.5, anchor: 'middle' }));
  // 推过头：1.0→1.5
  body.push(`<circle class="sig-cell" style="--i:0.8" cx="${X(1.5)}" cy="104" r="4.5" fill="var(--seal-deep)"/>`);
  body.push(cap(X(1.5), 140, 'lr 过大：推到 1.5', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'ok', 36, 158, 316, 80, '#a9bfa9'));
  body.push(cap(52, 180, '正常：第二 epoch 开头即 1.2', { size: 10.5, weight: 650 }));
  body.push(cap(52, 200, '再往上立即压平，剩余复用价值为零', { size: 9 }));
  body.push(cap(52, 216, '后续 epoch 只占住一个 minibatch 位置', { size: 9, color: 'var(--ink-faint)' }));
  body.push(gradCard(UID, 'bad', 368, 158, 316, 80, '#cf9d92'));
  body.push(cap(384, 180, '推过头：第一 epoch 就到 1.5', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(384, 200, '此后九个 epoch 全部沉默', { size: 9 }));
  body.push(cap(384, 216, '沉默样本占比 = clipfrac 随 K 的爬升段', { size: 9, color: 'var(--ink-faint)' }));

  sealNote(body, 36, 252, 648, 'clip 同时做两件事：对单步走太远截断（信任域），对数据变陈旧折价（off-policy）—— 它不是无偏校正');

  return scene(720, 292, body, { label: '陈旧偏差：ratio 数轴上 clip 带 0.8-1.2，正常 epoch1 推到 1.2 后沉默，lr 过大推到 1.5 后九个 epoch 沉默' }).svg();
}

/* ============================================================
 * 8.4 §1（block 0）— PPO 四组件 vs GRPO 三组件
 * ============================================================ */
function grpoVsPpo() {
  const UID = 'p8l';
  const body = [];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };
  body.push(gradDefs(UID, [['ppo', '#fbf7ef', '#f4ecdd'], ['grpo', '#ecf2ec', '#dfe9df'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, '组件结构对照：GRPO 把 baseline 从「学出来的 V」换成「同 prompt 组内均值」—— critic 与 GAE 整组删除', { size: 12, color: 'var(--ink-soft)' }));

  /* 左：PPO 四组件 */
  body.push(gradCard(UID, 'ppo', 16, 48, 336, 248, '#cbb98d'));
  body.push(cap(32, 70, 'PPO-RLHF · 四组件', { size: 11, weight: 650 }));
  const pOld = add(node({ id: 'pOld', x: 32, y: 84, w: 104, h: 44, role: 'data', title: 'π_old', mono: true, titleSize: 11.5, sub: 'actor', subSize: 9 }));
  const pCri = add(node({ id: 'pCri', x: 32, y: 156, w: 104, h: 44, role: 'proj', title: 'critic V_ψ', mono: true, titleSize: 11 }));
  const pRef = add(node({ id: 'pRef', x: 32, y: 228, w: 104, h: 44, role: 'cache', title: 'π_ref', mono: true, titleSize: 11.5, sub: '冻结', subSize: 9 }));
  const pRm = add(node({ id: 'pRm', x: 204, y: 84, w: 132, h: 44, role: 'attn', title: 'reward model', titleSize: 11 }));
  const pGae = add(node({ id: 'pGae', x: 204, y: 156, w: 132, h: 44, role: 'op', title: 'GAE → Â_t', mono: true, titleSize: 11 }));
  body.push(edge(pOld, pRm, { nodes, pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 0 }));
  body.push(cap(170, 78, 'rollout', { size: 9, anchor: 'middle' }));
  body.push(edge(pCri, pGae, { nodes, pulse: true, dur: 2.0, delay: 0.3, uid: UID, eid: 1 }));
  body.push(cap(170, 150, 'V(s_t)', { mono: true, size: 9, anchor: 'middle' }));
  body.push(edge(pRm, pGae, { nodes, portFrom: pRm.bottom, portTo: pGae.top, pulse: true, dur: 1.8, delay: 0.5, uid: UID, eid: 2 }));
  body.push(edge(pRef, pGae, { nodes, portTo: [204, 192], dash: true, pulse: true, dur: 2.2, delay: 0.65, uid: UID, eid: 6 }));
  body.push(cap(32, 216, 'KL 逐 token 折进 reward（式 3）', { size: 9 }));
  body.push(cap(270, 216, 'Â_t → L_CLIP（8.3）', { mono: true, size: 9, anchor: 'middle' }));

  /* 右：GRPO 三组件 */
  body.push(gradCard(UID, 'grpo', 368, 48, 336, 248, '#a9bfa9'));
  body.push(cap(384, 70, 'GRPO · 三组件', { size: 11, weight: 650 }));
  const gOld = add(node({ id: 'gOld', x: 384, y: 84, w: 104, h: 44, role: 'data', title: 'π_old', mono: true, titleSize: 11.5, sub: 'actor', subSize: 9 }));
  const gRef = add(node({ id: 'gRef', x: 384, y: 156, w: 104, h: 44, role: 'cache', title: 'π_ref', mono: true, titleSize: 11.5, sub: '冻结', subSize: 9 }));
  const gRm = add(node({ id: 'gRm', x: 556, y: 84, w: 132, h: 44, role: 'attn', title: 'reward / 规则', titleSize: 11, sub: '验证器（RLVR）', subSize: 9 }));
  const gBase = add(node({ id: 'gBase', x: 540, y: 156, w: 148, h: 52, role: 'op', title: 'Â_i=(r_i−mean)/std', mono: true, titleSize: 9.5, sub: '组内 G 条共享同一值', subSize: 9 }));
  body.push(edge(gOld, gRm, { nodes, pulse: true, dur: 2.0, delay: 0, uid: UID, eid: 3 }));
  body.push(cap(522, 78, '同 prompt 采 G 条', { size: 9, anchor: 'middle' }));
  const rh = [13, 20, 8, 16, 11];
  rh.forEach((h, i) => {
    body.push(`<rect class="dia-bar dia-bar-warm sig-bar" style="--i:${(0.4 + i * 0.15).toFixed(2)};transform-origin:center bottom" x="${566 + i * 15}" y="${150 - h}" width="10" height="${h}" rx="2"/>`);
  });
  body.push(edge([620, 150], gBase, { nodes, portTo: gBase.top, pulse: true, dur: 1.8, delay: 0.5, uid: UID, eid: 4 }));
  body.push(cap(648, 140, 'r_1..r_G', { mono: true, size: 9 }));
  body.push(edge(gRef, gBase, { nodes, portTo: [540, 182], dash: true, pulse: true, dur: 2.2, delay: 0.8, uid: UID, eid: 5 }));
  body.push(cap(436, 216, 'k3 KL 进 loss（§3）', { size: 9, anchor: 'middle' }));
  body.push(`<rect x="384" y="228" width="150" height="44" rx="12" fill="none" stroke="var(--rule)" stroke-width="1.2" stroke-dasharray="5 4"/>`);
  body.push(cap(459, 254, 'critic + GAE 整组删除', { size: 9.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(36, 320, '显存收益是「约一个 actor 的量级」而非百分比：critic 网络、价值损失、GAE 递推一并消失（8.5 式 1 的 16N_c 项）', { size: 10 }));
  body.push(cap(36, 338, 'KL 换位置：进 reward 参与 GAE/组基线的全部下游；进 loss 与 advantage 解耦、只起锚定作用（式 2 末项）', { size: 10 }));
  sealNote(body, 36, 350, 648, '动机（DeepSeekMath §4.1.1）：RM 本就训在同题两两比较上 —— 组内相对与 RM 的比较本性对齐，同 prompt 内自校准');

  return scene(720, 390, body, { label: 'PPO 四组件对 GRPO 三组件：critic 与 GAE 删除，组内均值当基线，KL 从 reward 挪进 loss' }).svg();
}

/* ============================================================
 * 8.4 §3（afterHeading）— k1/k2/k3 KL 估计器
 * ============================================================ */
function klEstimators() {
  const UID = 'p8m';
  const body = [];
  body.push(gradDefs(UID, [['k1', '#f8ebe6', '#f1d8cf'], ['k2', '#f7edde', '#f0e1c8'], ['k3', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['soft', '#c9c4b8', '#b3ada0']]));

  body.push(cap(36, 28, 'KL 估计器三选一：k3 无偏 + 恒正 + 低方差，严格占优（真 KL=0.005 的数值对照）', { size: 12, color: 'var(--ink-soft)' }));

  const est = [
    ['k1', 36, 'k1 = −log r', '无偏，但约半数样本为负', '方差高（std/真值 ≈ 20）', '#cf9d92'],
    ['k2', 250, 'k2 = ½(log r)²', '恒正、方差低，但有偏', '近端偏差 0.2%，KL=0.5 时涨到 25%', '#cbb98d'],
    ['k3', 464, 'k3 = (r−1) − log r', '无偏 + 恒正 + 低方差', 'std/真值 ≈ 1.42', '#a9bfa9'],
  ];
  est.forEach(([g, x, f, p1, p2, stroke]) => {
    body.push(gradCard(UID, g, x, 56, 200, 92, stroke));
    body.push(cap(x + 14, 80, f, { mono: true, size: 11, weight: 650 }));
    body.push(cap(x + 14, 102, p1, { size: 9 }));
    body.push(cap(x + 14, 120, p2, { size: 9, color: g === 'k3' ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
    body.push(cap(x + 14, 138, g === 'k3' ? '控制变量 r−1（零期望）' : g === 'k2' ? 'f-散度二阶等价只在近端' : '定义即无偏', { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // std/真值 条（unit 18px）
  body.push(cap(36, 176, '标准差 / 真值（真 KL=0.005，条宽 ∝ 倍数）：', { size: 10.5 }));
  body.push(cap(150, 199, 'k1', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="188" width="${20 * 18}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 20 * 18 + 8, 200, '≈ 20×', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(150, 229, 'k3', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="218" width="${1.42 * 18}" height="16" rx="3" fill="url(#${UID}-soft)"/>`);
  body.push(cap(160 + 1.42 * 18 + 8, 230, '≈ 1.42×（低一个数量级）', { mono: true, size: 9.5 }));

  body.push(cap(36, 262, 'k3 对 k1 加控制变量 r−1（零期望），负相关部分相消；log x ≤ x−1 保证恒正。DeepSeekMath 式 (4) 选用的正是它', { size: 10 }));
  sealNote(body, 36, 274, 648, '同一对估计器角色不同：监控位容忍高方差（k1 作 old_approx_kl），进损失位优先低方差（k3 作 approx_kl / KL 项）');

  return scene(720, 314, body, { label: 'k1/k2/k3 KL 估计器：k1 无偏高方差 std 20 倍，k2 恒正有偏，k3 无偏恒正低方差 std 1.42 倍严格占优' }).svg();
}

/* ============================================================
 * 8.4 §6（afterHeading）— DAPO 工业四件套
 * ============================================================ */
function dapoKit() {
  const UID = 'p8n';
  const body = [];
  body.push(gradDefs(UID, [['hi', '#f8ebe6', '#f1d8cf'], ['card', '#fbf7ef', '#f4ecdd'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077']]));

  body.push(cap(36, 28, 'DAPO 工业四件套：clip-higher 放开上界，让低概率探索 token 提得动（Qwen2.5-32B）', { size: 12, color: 'var(--ink-soft)' }));

  // clip-higher 算术
  body.push(gradCard(UID, 'hi', 36, 52, 648, 96, '#cf9d92'));
  body.push(cap(52, 74, '(1) Clip-Higher：上下界解耦 ε_low=0.2 / ε_high=0.28', { size: 11, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(52, 96, '探索 token π_old=0.01：对称上限 0.012 → clip-higher 0.0128', { mono: true, size: 9.5 }));
  body.push(cap(52, 114, '利用 token π_old=0.9：对称上限 1.08 → clip-higher 1.152', { mono: true, size: 9.5 }));
  body.push(cap(52, 134, '被上截断的 token 平均概率 < 0.2 —— 上界 clip 约束的恰是低概率探索；下界不加宽（防采样空间塌缩）', { size: 9, color: 'var(--ink-faint)' }));

  // 其余三件
  const trio = [
    ['(2) Dynamic Sampling', '过滤全对/全错组（advantage 恒零）', '过采样填满有效 prompt，G=16'],
    ['(3) Token 级聚合', '按全批 token 总数归一', '长样本不再被 1/|o_i| 稀释'],
    ['(4) Overlong 软惩罚', '缓冲区线性递增惩罚', '16384 + 4096 缓冲，L_max=20480'],
  ];
  trio.forEach(([t, s1, s2], i) => {
    const x = 36 + i * 218;
    body.push(gradCard(UID, 'card', x, 164, 206, 78, '#cbb98d'));
    body.push(cap(x + 12, 186, t, { size: 10, weight: 650 }));
    body.push(cap(x + 12, 206, s1, { size: 8.5 }));
    body.push(cap(x + 12, 224, s2, { size: 8.5, color: 'var(--ink-faint)' }));
  });

  // AIME 30→50 条
  body.push(cap(36, 268, 'AIME 2024 得分（条宽 ∝ 分数）：', { size: 10.5 }));
  body.push(cap(150, 291, 'vanilla GRPO', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="280" width="${30 * 6}" height="16" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(160 + 30 * 6 + 8, 292, '30', { mono: true, size: 9.5 }));
  body.push(cap(150, 321, 'DAPO 四件套', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="310" width="${50 * 6}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(160 + 50 * 6 + 8, 322, '50（超 R1-Zero-Qwen-32B 的 47，步数 ×50%）', { mono: true, size: 9, color: 'var(--seal-deep)' }));

  return scene(720, 344, body, { label: 'DAPO 四件套：clip-higher 解耦 0.2/0.28、dynamic sampling 过滤全对全错组、token 级聚合、overlong 软惩罚；AIME 30→50' }).svg();
}

/* ============================================================
 * 8.4 §7（afterHeading）— GSPO 序列级 ratio
 * ============================================================ */
function gspoRatio() {
  const UID = 'p8o';
  const body = [];
  body.push(gradDefs(UID, [['prod', '#c4503f', '#a83228'], ['geo', '#cbb98d', '#b3a077'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, 'GSPO：把 ratio 提到序列级，长度归一化让 clip 半径有共同语义（逐 token 0.95/1.05 交替）', { size: 12, color: 'var(--ink-soft)' }));

  // 漂移条（条宽 ∝ ratio，unit 300px）
  body.push(cap(36, 56, '序列连乘 ratio ∏r_t 随长度漂移，几何平均 s_i 稳在 ≈0.999（条宽 ∝ ratio）：', { size: 10.5 }));
  const rows = [
    ['T=100 连乘', 0.882, 'prod', '0.882（漂移 12%）'],
    ['T=1000 连乘', 0.29, 'prod', '0.29（漂移 71%）'],
    ['T=100 几何平均', 0.999, 'geo', '≈0.999'],
    ['T=1000 几何平均', 0.999, 'geo', '≈0.999'],
  ];
  rows.forEach(([lab, v, g, val], i) => {
    const y = 70 + i * 28;
    body.push(cap(160, y + 12, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="170" y="${y}" width="${(v * 300).toFixed(1)}" height="15" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(170 + v * 300 + 8, y + 12, val, { mono: true, size: 9, color: g === 'prod' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(gradCard(UID, 'panel', 36, 196, 648, 56, '#cbb98d'));
  body.push(cap(52, 218, 'clip 半径差一个量级：GRPO 0.2/0.27（token 级）vs GSPO 3e-4/4e-4（序列级），约 600 倍', { size: 10.5, weight: 650 }));
  body.push(cap(52, 238, '机制：连乘把扰动相加在指数上（O(T) 累积），几何平均摊回 O(1) —— 半径差与典型 CoT 长度同阶，不是调参巧合', { size: 9, color: 'var(--ink-faint)' }));

  sealNote(body, 36, 266, 648, '原则：reward 发给整条序列，off-policy 校正就该在序列级；MoE 训练免 Routing Replay，已用于 Qwen3 系列');

  return scene(720, 306, body, { label: 'GSPO 序列级 ratio：连乘 T=100 漂到 0.882、T=1000 漂到 0.29，几何平均稳在 0.999；clip 半径 GRPO 0.2 对 GSPO 3e-4 约 600 倍' }).svg();
}

/* ============================================================
 * 8.5 §1（block 0）— 一次 RL iteration 五步数据流
 * ============================================================ */
function rlIteration() {
  const UID = 'p8p';
  const body = [];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };
  body.push(gradDefs(UID, [['pb', '#f7edde', '#f0e1c8'], ['data', '#f3f1ea', '#e8e4d8'], ['norm', '#ecf2ec', '#dfe9df'], ['op', '#f0f0f4', '#e4e4ea'], ['attn', '#f8ebe6', '#f1d8cf'], ['proj', '#ecf0f6', '#dfe6ef']]));

  body.push(cap(36, 28, '一次 RL iteration：五步数据流（PPO 全配置；GRPO 砍掉 critic 一支，8.4）', { size: 12, color: 'var(--ink-soft)' }));

  const pb = add(node({ id: 'pb', x: 36, y: 44, w: 124, h: 30, role: 'plain', title: 'prompt batch', mono: true, titleSize: 10.5 }));
  const defs = [
    ['① rollout', '推理引擎 · θ_old', 'data', 'GRPO：每 prompt G 条'],
    ['② 打分', 'ref logp + RM/规则', 'norm', '逐 token KL(ref‖θ_old)'],
    ['③ advantage', 'GAE / 组基线', 'op', '聚合在编排侧'],
    ['④ 多 epoch 更新', 'actor（与 critic）→ θ', 'attn', 'PPO clip / GRPO 目标'],
    ['⑤ 权重同步', 'θ → rollout 引擎', 'proj', '每轮一次（§4）'],
  ];
  const ns = defs.map((d, i) =>
    add(node({ id: `st${i}`, x: 36 + i * 138, y: 90, w: 126, h: 62, role: d[2], title: d[0], titleSize: 11, sub: d[1], subSize: 8.5 }))
  );
  defs.forEach((d, i) => {
    if (d[3]) body.push(cap(36 + i * 138 + 63, 170, d[3], { size: 8.5, anchor: 'middle' }));
  });
  body.push(edge(pb, ns[0], { nodes, portFrom: pb.bottom, portTo: ns[0].top, pulse: true, dur: 1.6, delay: 0, uid: UID, eid: 'in' }));
  for (let i = 0; i < 4; i++) body.push(edge(ns[i], ns[i + 1], { nodes, pulse: true, dur: 2.0, delay: 0.2 + i * 0.25, uid: UID, eid: i }));

  const back = 'M712 152 V212 H160 V154';
  body.push(`<path class="dia-edge strong" d="${back}"/>`);
  body.push(`<polygon points="160,146 155,156 165,156" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(back, { dur: 3.4, delay: 1.2, r: 4 }));
  body.push(cap(394, 230, '下一轮 iteration（θ_old ← θ）', { size: 10, anchor: 'middle', color: 'var(--ink)' }));

  body.push(cap(36, 264, '只有 ④ 是常规训练（并行与显存计算归 4.x–6.x）；①⑤ 的第二套引擎与 ②③ 的多模型编排，是第 1–7 章之外的新成本', { size: 10 }));
  sealNote(body, 36, 276, 648, 'OpenRLHF profile（LLaMA2-7B + A100，其 §3.2）：PPO 样本生成阶段占整体训练时间 80% —— 引擎拆分（§3）的直接动机');

  return scene(720, 316, body, { label: 'RL iteration 五步：rollout、打分、advantage 聚合、多 epoch 更新、权重同步成环' }).svg();
}

/* ============================================================
 * 8.5 §3（block 1）— single-controller 星型编排
 * ============================================================ */
function singleController() {
  const UID = 'p8q';
  const body = [];
  const nodes = [];
  const add = (n) => { nodes.push(n); body.push(n.svg); return n; };
  body.push(gradDefs(UID, [['actor', '#f8ebe6', '#f1d8cf'], ['critic', '#eef1f4', '#e2e7ec'], ['roll', '#f7edde', '#f0e1c8'], ['ref', '#f5efe2', '#ece2cc'], ['ctrl', '#f0f0f4', '#e4e4ea']]));

  body.push(cap(36, 24, 'single-controller：编排进程居中调度四组模型，数据以 TensorDict / DataProto 形态流转（veRL / HybridFlow）', { size: 12, color: 'var(--ink-soft)' }));

  const actor = add(node({ id: 'actor', x: 36, y: 70, w: 210, h: 62, role: 'attn', title: 'actor 训练组', titleSize: 12, sub: 'Megatron / FSDP · TP×PP×DP', subSize: 9 }));
  body.push(cap(141, 152, '训练态 16N_a', { mono: true, size: 9, anchor: 'middle' }));
  const critic = add(node({ id: 'critic', x: 36, y: 288, w: 210, h: 58, role: 'proj', title: 'critic 训练组', titleSize: 12, sub: '同栈 · PPO 才有（16N_c）', subSize: 9 }));
  const rollout = add(node({ id: 'rollout', x: 474, y: 70, w: 210, h: 62, role: 'data', title: 'rollout 引擎组', titleSize: 12, sub: 'vLLM × n 实例 · 自身 TP_g 分片', subSize: 9 }));
  body.push(cap(579, 152, '2N_a + KV cache', { mono: true, size: 9, anchor: 'middle' }));
  const refrm = add(node({ id: 'refrm', x: 474, y: 288, w: 210, h: 58, role: 'cache', title: 'ref / RM 推理组', titleSize: 12, sub: '2N_a / 2N_r · 前向 only', subSize: 9 }));
  const ctrl = add(node({ id: 'ctrl', x: 270, y: 176, w: 180, h: 66, role: 'op', title: 'single-controller', mono: true, titleSize: 11.5, sub: '编排进程 · 数据流顺序与搬运', subSize: 8.5 }));
  body.push(cap(360, 262, '③ advantage 聚合在编排侧（GAE 8.2 / 组基线 8.4）', { size: 9, anchor: 'middle' }));

  body.push(edge(ctrl, rollout, { nodes, portFrom: [450, 194], portTo: [510, 132], pulse: true, dur: 2.2, delay: 0, uid: UID, eid: 0 }));
  body.push(cap(600, 166, '① prompt 下发 / 经验回传', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(ctrl, refrm, { nodes, portFrom: [450, 226], portTo: [510, 300], pulse: true, dur: 2.2, delay: 0.3, uid: UID, eid: 1 }));
  body.push(cap(592, 262, '② 打分（RM 或规则验证器）', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(ctrl, actor, { nodes, portFrom: [270, 194], portTo: [216, 132], pulse: true, dur: 2.2, delay: 0.6, uid: UID, eid: 2 }));
  body.push(cap(160, 166, '④ 更新 θ', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(edge(ctrl, critic, { nodes, portFrom: [270, 226], portTo: [212, 302], dash: true, pulse: true, dur: 2.2, delay: 0.75, uid: UID, eid: 3 }));
  body.push(cap(150, 270, '④ 同更（PPO）', { size: 9, anchor: 'middle' }));
  const sync = 'M141 70 V50 H579 V68';
  body.push(`<path class="dia-edge strong" d="${sync}"/>`);
  body.push(`<polygon points="579,76 574,66 584,66" fill="var(--ink-soft)"/>`);
  body.push(pathPulse(sync, { dur: 3.0, delay: 1.0, r: 4 }));
  body.push(cap(360, 44, '⑤ 权重同步：训练侧 θ → rollout 引擎（每轮一次；resharding 归 §4）', { size: 9.5, anchor: 'middle', color: 'var(--seal-deep)', weight: 600 }));

  body.push(cap(36, 380, '常驻成本（式 1）：actor 16N_a + critic 16N_c + ref 2N_a + RM 2N_r + rollout 副本 2N_a + KV —— 同尺寸 ≈ 38N + KV', { size: 10 }));
  sealNote(body, 36, 392, 648, '省显存两条：训练态上 ZeRO-1（16N → 4N + 12N/d）；GRPO 去 critic、RLVR 换规则验证器 → 20N（省 47%，代价搬进 KV 项）');

  return scene(720, 432, body, { label: 'single-controller 架构：编排进程居中，actor/critic 训练组、rollout 引擎组、ref/RM 推理组四向辐射，五步数据流编号' }).svg();
}

/* ============================================================
 * 8.5 §4（block 2）— micro-DP 8 卡 resharding
 * ============================================================ */
function microDp() {
  const UID = 'p8r';
  const body = [];
  body.push(gradDefs(UID, [['gpu', '#eef1f4', '#e2e7ec'], ['grp', '#f7edde', '#f0e1c8'], ['seal', '#c4503f', '#a83228'], ['warm', '#cbb98d', '#b3a077'], ['soft', '#c9c4b8', '#b3ada0']]));

  body.push(cap(36, 28, '3D-HybridEngine：micro-DP 小组内 all-gather，通信与冗余同时降（8 卡例：训练 (4,1,2) → 生成 (2,1)，d_g=2）', { size: 11.5, color: 'var(--ink-soft)' }));

  // 8 GPU 芯片
  for (let i = 0; i < 8; i++) {
    const x = 36 + i * 82;
    body.push(gradCard(UID, 'gpu', x, 56, 72, 40, '#aebcd2', 7));
    body.push(cap(x + 36, 74, `G${i + 1}`, { mono: true, size: 11, anchor: 'middle', weight: 650 }));
    body.push(cap(x + 36, 89, '持 M/4', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  }
  // 训练 TP 组括弧（两段各罩一组）
  body.push(`<path class="dia-edge" d="M36 104 H354"/>`);
  body.push(`<path class="dia-edge" d="M364 104 H682"/>`);
  body.push(cap(360, 118, '训练 TP 组：{G1..G4} 与 {G5..G8}（每卡持 M/4）', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));
  // 生成 TP_g 组（按 t/t_g=2 间隔交错取 rank，与章节围栏同文）
  body.push(cap(36, 136, '生成 TP_g 组：{G1,G3} {G2,G4} {G5,G7} {G6,G8}（每卡需 M/2）', { size: 9, mono: true }));
  // micro-DP 组
  body.push(cap(36, 160, 'micro-DP 组（沿生成 TP/PP 维相邻 rank 顺次编组）：', { size: 10 }));
  const groups = [['{G1,G2}', 36], ['{G3,G4}', 200], ['{G5,G6}', 364], ['{G7,G8}', 528]];
  groups.forEach(([lab, x], i) => {
    body.push(gradCard(UID, 'grp', x, 170, 148, 36, '#cbb98d', 7));
    body.push(cap(x + 74, 193, lab, { mono: true, size: 10.5, anchor: 'middle', weight: 650 }));
  });
  body.push(cap(36, 224, 'G1 的生成分片 = G1、G2 训练分片之并 → 组内一次 all-gather，各卡只收 (d_g−1)/(tp)·M = M/4', { size: 9.5 }));
  sealNote(body, 36, 236, 648, '零冗余：每卡生成分片 = 本组各卡训练分片之并，本地分片直接复用，只需组内 all-gather 补齐缺的部分');

  // 通信系数条（unit 300px）
  body.push(cap(36, 280, '转换通信量（每卡，条宽 ∝ 系数）：', { size: 10.5 }));
  const comm = [['DS-Chat 形态', 0.875, 'soft', '0.875M'], ['HybridFlow-V', 0.75, 'warm', '0.75M'], ['HybridFlow micro-DP', 0.25, 'seal', '0.25M']];
  comm.forEach(([lab, v, g, val], i) => {
    const y = 294 + i * 26;
    body.push(cap(190, y + 12, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="200" y="${y}" width="${v * 300}" height="15" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(200 + v * 300 + 8, y + 12, val, { mono: true, size: 9, color: i === 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(36, 386, '峰值显存从全量 M 降到生成分片 M/(t_g·p_g)；各 micro-DP 组 all-gather 互不依赖、并发执行（论文 §5.3）', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 402, body, { label: 'micro-DP 8 卡 resharding：训练 TP 组每卡持 M/4，生成 TP_g 交错分组，micro-DP 组内 all-gather 各收 M/4，通信系数 DS-Chat 0.875 对 HybridFlow 0.25，零冗余' }).svg();
}

/* ============================================================
 * 8.5 §2（afterHeading）— 四模型同驻显存
 * ============================================================ */
function fourModelMem() {
  const UID = 'p8s';
  const body = [];
  body.push(gradDefs(UID, [['act', '#c4503f', '#a83228'], ['cri', '#cf9d92', '#b87f73'], ['ref', '#cbb98d', '#b3a077'], ['rm', '#c9c4b8', '#b3ada0'], ['roll', '#aebcd2', '#9fb0c6'], ['kv', '#e2e7ec', '#d9e1ea'], ['save', '#ecf2ec', '#dfe9df']]));

  body.push(cap(36, 28, '四个模型同驻显存：PPO 全配置 38N + KV，单卡 80 GB 装不下一个训练态 actor（112 GB）', { size: 12, color: 'var(--ink-soft)' }));

  // 堆叠条（unit 7px/N，38N→266）
  body.push(cap(36, 56, '常驻字节（同尺寸 N，模型条宽 ∝ N 系数，KV 宽度示意；全 7B 时合计 266 GB）：', { size: 10.5 }));
  const segs = [['actor 16N', 16, 'act'], ['critic 16N', 16, 'cri'], ['ref 2N', 2, 'ref'], ['RM 2N', 2, 'rm'], ['rollout 2N', 2, 'roll']];
  let cx = 36;
  segs.forEach(([lab, n, g], i) => {
    const w = n * 12;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.12).toFixed(2)}" x="${cx}" y="68" width="${w}" height="26" rx="3" fill="url(#${UID}-${g})"/>`);
    if (n >= 16) body.push(cap(cx + w / 2, 85, lab, { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
    cx += w + 3;
  });
  body.push(`<rect class="sig-bar" style="--i:0.6" x="${cx}" y="68" width="60" height="26" rx="3" fill="url(#${UID}-kv)" stroke="var(--ink-faint)" stroke-width="1" stroke-dasharray="4 3"/>`);
  body.push(cap(cx + 30, 85, 'KV（示意）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 112, 'actor 16N + critic 16N + ref 2N + RM 2N + rollout 2N = 38N；ref/RM/rollout 仅前向，训练态才需 16N', { size: 9, color: 'var(--ink-faint)' }));
  // 2N 窄段色序对照（段宽 24px 放不下标签，用同色图例按条序对照）
  const legend = [['ref', 'ref 2N', 36], ['rm', 'RM 2N', 118], ['roll', 'rollout 2N', 196]];
  legend.forEach(([g, lab, x]) => {
    body.push(`<rect x="${x}" y="122" width="12" height="10" rx="2" fill="url(#${UID}-${g})"/>`);
    body.push(cap(x + 17, 131, lab, { size: 8.5, color: 'var(--ink-faint)' }));
  });
  body.push(cap(290, 131, '（各 14 GB @7B，色序与上条一致）', { size: 8.5, color: 'var(--ink-faint)' }));

  // 单卡对照
  body.push(`<rect x="36" y="146" width="648" height="44" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>`);
  body.push(cap(52, 166, '单卡 80 GB < 训练态 actor 16×7 = 112 GB —— 切分不是优化选项，而是前提', { size: 10.5, weight: 650, color: 'var(--seal-deep)' }));
  body.push(cap(52, 182, '全 70B 总量 2.66 TB，对照 128×80 GB（约 10 TB）放得下，但每张卡放谁仍是放置问题（§3）', { size: 9, color: 'var(--ink-faint)' }));

  // 省显存条
  body.push(cap(36, 214, '两条省显存手段（条宽 ∝ N 系数）：', { size: 10.5 }));
  body.push(cap(150, 237, 'PPO 全配置', { size: 9.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0" x="160" y="226" width="${38 * 6}" height="16" rx="3" fill="url(#${UID}-act)"/>`);
  body.push(cap(160 + 38 * 6 + 8, 238, '38N', { mono: true, size: 9.5 }));
  body.push(cap(150, 267, 'GRPO+RLVR', { size: 9.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="256" width="${20 * 6}" height="16" rx="3" fill="url(#${UID}-save)"/>`);
  body.push(cap(160 + 20 * 6 + 8, 268, '20N（省 47%：去 critic 16N_c + 去 RM 2N_r）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, 'ZeRO-1（d=64）：训练态每模型 16N → 4N + 12N/d ≈ 4.2N；代价不在显存，在 rollout —— GRPO 每 prompt 采 G 条，KV 与时长同步乘 G', { size: 9.5, color: 'var(--ink-faint)' }));

  return scene(720, 312, body, { label: '四模型显存：actor16N+critic16N+ref2N+RM2N+rollout2N+KV=38N，7B 合计 266GB，单卡 80GB 装不下 112GB actor；GRPO+RLVR 降到 20N 省 47%' }).svg();
}

/* ============================================================
 * 8.5 §4（afterHeading）— 权重同步下界
 * ============================================================ */
function weightSync() {
  const UID = 'p8t';
  const body = [];
  body.push(gradDefs(UID, [['fast', '#cbb98d', '#b3a077'], ['slow', '#c4503f', '#a83228'], ['panel', '#fbf7ef', '#f4ecdd']]));

  body.push(cap(36, 28, '权重同步每轮一次：耗时下界 = 权重字节 ÷ 带宽，慢链路把亚秒拖成数秒（t_sync ≥ 2N_a/B）', { size: 12, color: 'var(--ink-soft)' }));

  // 同步时间条（unit 50px/s）
  body.push(cap(36, 56, '每轮同步下界（条宽 ∝ 时间 s；带宽取 HybridFlow 测试床：节点内 600 GB/s、节点间 25 GB/s）：', { size: 10 }));
  const rows = [
    ['7B · NVLink 600', 0.023, 'fast', '≈ 0.023 s'],
    ['70B · NVLink 600', 0.23, 'fast', '≈ 0.23 s（亚秒）'],
    ['7B · 跨节点 25', 0.56, 'slow', '≈ 0.56 s'],
    ['70B · 跨节点 25', 5.6, 'slow', '≈ 5.6 s 起步'],
  ];
  rows.forEach(([lab, v, g, val], i) => {
    const y = 70 + i * 28;
    body.push(cap(170, y + 12, lab, { size: 9, anchor: 'end' }));
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.15).toFixed(2)}" x="180" y="${y}" width="${Math.max(2, v * 50).toFixed(1)}" height="15" rx="3" fill="url(#${UID}-${g})"/>`);
    body.push(cap(180 + Math.max(2, v * 50) + 8, y + 12, val, { mono: true, size: 9, color: g === 'slow' ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  body.push(gradCard(UID, 'panel', 36, 196, 648, 48, '#cbb98d'));
  body.push(cap(52, 216, '第三条路径：共享存储（checkpoint 写 CPU/磁盘再加载，走 PCIe 约 10-12 GB/s）', { size: 10.5, weight: 650 }));
  body.push(cap(52, 234, '70B 一次十几秒级 —— 只有两个引擎不在同一 NCCL 域（跨集群、异构）时才值得', { size: 9, color: 'var(--ink-faint)' }));

  sealNote(body, 36, 258, 648, '放置与同步带宽是设计输入，不是事后调优项 —— 等训练跑起来才发现同步走慢链路，再改放置的代价就高了');

  return scene(720, 298, body, { label: '权重同步下界 t≥2N_a/B：7B/70B 在 600 GB/s 为 0.023/0.23s，25 GB/s 为 0.56/5.6s，共享存储十几秒' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  { dim: 'training', slug: '08-rl-math/01-policy-gradient', replacesBlock: 0, title: 'LLM 即 MDP：逐 token 状态链，奖励只在末端', svg: mdpChain },
  { dim: 'training', slug: '08-rl-math/01-policy-gradient', afterHeading: /^## 3\. /, title: 'log-derivative trick 三步：环境项被清零', svg: logDerivTrick },
  { dim: 'training', slug: '08-rl-math/01-policy-gradient', afterHeading: /^### 5\.2 /, title: '最优 baseline 不是 V：三动作算例', svg: optimalBaseline },
  { dim: 'training', slug: '08-rl-math/01-policy-gradient', afterHeading: /^### 7\.1 /, title: '噪声地板随 T 线性涨，baseline 砍 μ_R²', svg: noiseFloor },
  { dim: 'training', slug: '08-rl-math/02-actor-critic-and-gae', replacesBlock: 0, title: 'actor-critic 联合 loss：δ → Â → 一次 backward', svg: actorCritic },
  { dim: 'training', slug: '08-rl-math/02-actor-critic-and-gae', afterHeading: /^## 4\. /, title: 'δ 就是 advantage：bootstrap 分离下游噪声', svg: deltaUnbiased },
  { dim: 'training', slug: '08-rl-math/02-actor-critic-and-gae', afterHeading: /^### 5\.2 /, title: 'GAE 的 λ：偏差-方差旋钮', svg: gaeLambda },
  { dim: 'training', slug: '08-rl-math/03-ppo', replacesBlock: 0, title: 'PPO clip：界内线性、界外平台（A = ±2）', svg: ppoClip },
  { dim: 'training', slug: '08-rl-math/03-ppo', afterHeading: /^## 2\. /, title: 'importance sampling：ratio 只纠动作分布', svg: isReuse },
  { dim: 'training', slug: '08-rl-math/03-ppo', replacesBlock: 1, title: 'PPO 一轮：rollout 冻结 → GAE → K epoch 更新', svg: ppoLoop },
  { dim: 'training', slug: '08-rl-math/03-ppo', afterHeading: /^### 4\.2 /, title: '陈旧偏差：ratio 推过界，样本就沉默', svg: staleness },
  { dim: 'training', slug: '08-rl-math/04-grpo-and-variants', replacesBlock: 0, title: 'PPO 四组件 vs GRPO 三组件：critic/GAE 消失', svg: grpoVsPpo },
  { dim: 'training', slug: '08-rl-math/04-grpo-and-variants', afterHeading: /^## 3\. /, title: 'k1/k2/k3：k3 无偏恒正低方差', svg: klEstimators },
  { dim: 'training', slug: '08-rl-math/04-grpo-and-variants', afterHeading: /^## 6\. /, title: 'DAPO 工业四件套：clip-higher 放开上界', svg: dapoKit },
  { dim: 'training', slug: '08-rl-math/04-grpo-and-variants', afterHeading: /^## 7\. /, title: 'GSPO：序列级 ratio 与长度归一化', svg: gspoRatio },
  { dim: 'training', slug: '08-rl-math/05-llm-rl-systems', replacesBlock: 0, title: '一次 RL iteration 的五步数据流', svg: rlIteration },
  { dim: 'training', slug: '08-rl-math/05-llm-rl-systems', afterHeading: /^## 2\. /, title: '四模型同驻显存：38N + KV', svg: fourModelMem },
  { dim: 'training', slug: '08-rl-math/05-llm-rl-systems', replacesBlock: 1, title: 'single-controller：四组模型的星型编排', svg: singleController },
  { dim: 'training', slug: '08-rl-math/05-llm-rl-systems', afterHeading: /^## 4\. /, title: '权重同步下界：带宽决定亚秒还是数秒', svg: weightSync },
  { dim: 'training', slug: '08-rl-math/05-llm-rl-systems', replacesBlock: 2, title: 'micro-DP 8 卡 resharding：通信与冗余同降', svg: microDp },
];
