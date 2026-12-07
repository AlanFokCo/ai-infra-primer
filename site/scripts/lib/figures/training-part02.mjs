// training Part 2（02-optimizers）场景图：替换各章无语言围栏 ASCII 块 + 主要节签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言参考试点 gpu-p02.mjs。
// 脉冲渐变用页面级 PULSE_GRAD_DEFS 固定 id；所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）。
// 内容（数字/shape/机制）源自章节原文；坐标手算，升级构图后重查出框。

import { scene, node, edge, zone, cap as kitCap, bars, PULSE_GRAD_ID } from '../figure-kit.mjs';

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

// 轨迹追踪脉冲（匀速沿真实模拟路径）
const pathPulse = (d, { dur = 2.4, delay = 0, r = 3.8 } = {}) =>
  `<circle class="dia-pulse" r="${r}" fill="url(#${PULSE_GRAD_ID})">` +
  `<animateMotion dur="${dur}s" begin="${delay}s" repeatCount="indefinite" path="${d}"/></circle>`;

// 渐变 defs + 软阴影
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 朱砂提示条（设计化 callout）
const sealNote = (x, y, w, text, h = 26) =>
  `<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="var(--seal-wash)" stroke="var(--seal)" stroke-opacity="0.35"/>` +
  cap(x + 12, y + h / 2 + 4, text, { size: 10, color: 'var(--seal-deep)' });

// 双栏卡：左名/副标，右指标/副标
const dualCard = (UID, g, x, y, w, h, stroke, name, nsub, metric, msub, hot = false) => {
  let s = gradCard(UID, g, x, y, w, h, stroke);
  s += `<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="13">${name}</text>`;
  if (nsub) s += `<text class="dia-sub" x="${x + 16}" y="${y + 40}" font-size="9.5">${nsub}</text>`;
  if (metric) s += `<text class="dia-mono" x="${x + w - 16}" y="${y + 22}" text-anchor="end" font-size="12" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}"${hot ? ' font-weight="650"' : ''}>${metric}</text>`;
  if (msub) s += `<text class="dia-sub" x="${x + w - 16}" y="${y + 40}" text-anchor="end" font-size="9.5">${msub}</text>`;
  return s;
};

/* ============================================================
 * 2.1 §3（block 0）— momentum 速度形式 × EMA 形式：同一算法两种参数化
 * ============================================================ */
function momentumTwoForms() {
  const UID = 't2a0';
  const body = [];
  body.push(gradDefs(UID, [['warm', '#f7edde', '#f0e1c8'], ['cool', '#eef1f4', '#e2e7ec'], ['bridge', '#f4f0e3', '#ece4d0'], ['data', '#f3f1ea', '#e7e3d8']]));
  body.push(cap(36, 28, 'momentum 的两种写法是同一算法的两种参数化：换算只隔一个因子 1−β（式 10）', { size: 12.5, color: 'var(--ink-soft)' }));

  // 上通道：速度形式（式 8）
  body.push(cap(36, 58, '速度形式（式 8，PyTorch 约定）', { size: 10.5, weight: '650' }));
  const row = (y, g, upd, updSub, accTitle, accSub) => {
    body.push(gradCard(UID, 'data', 36, y, 84, 50, '#c6c0af', 8));
    body.push(`<text class="dia-title dia-mono" x="78" y="${y + 30}" text-anchor="middle" font-size="13">ĝ_t</text>`);
    body.push(gradCard(UID, g, 176, y, 250, 50, g === 'warm' ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="301" y="${y + 21}" text-anchor="middle" font-size="12">${accTitle}</text>`);
    body.push(`<text class="dia-sub" x="301" y="${y + 39}" text-anchor="middle" font-size="9">${accSub}</text>`);
    body.push(gradCard(UID, g, 482, y, 202, 50, g === 'warm' ? '#cbb98d' : '#aebcd2', 8));
    body.push(`<text class="dia-title dia-mono" x="583" y="${y + 21}" text-anchor="middle" font-size="12">${upd}</text>`);
    body.push(`<text class="dia-sub" x="583" y="${y + 39}" text-anchor="middle" font-size="9">${updSub}</text>`);
    body.push(edge([120, y + 25], [176, y + 25], { pulse: true, dur: 1.3, delay: 0, uid: UID, eid: `i${y}` }));
    body.push(arrowHead(176, y + 25, 1, 0));
    body.push(edge([426, y + 25], [482, y + 25], { pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: `o${y}` }));
    body.push(arrowHead(482, y + 25, 1, 0));
  };
  row(70, 'warm', 'θ ← θ − η·v', '步长乘在速度外', 'v ← β·v + ĝ', '速度累加器：权重和 → 1/(1−β)');
  // 下通道：EMA 形式（式 9）
  body.push(cap(36, 196, 'EMA 形式（式 9）', { size: 10.5, weight: '650' }));
  row(208, 'cool', 'θ ← θ − η′·m', '步长乘在平滑值外', 'm ← β·m + (1−β)·ĝ', 'EMA 平滑器：权重和 ≈ 1');

  // 变量代换桥
  body.push(gradCard(UID, 'bridge', 230, 138, 196, 36, '#c6c0af', 8));
  body.push(`<text class="dia-title dia-mono" x="328" y="161" text-anchor="middle" font-size="11.5">m = (1−β)·v</text>`);
  body.push(`<path class="dia-edge dash" d="M301 120 V 138"/>`);
  body.push(`<path class="dia-edge dash" d="M301 174 V 208"/>`);
  body.push(cap(440, 160, 'η′ = η/(1−β)（式 10）', { mono: true, size: 10.5, color: 'var(--ink-soft)' }));

  body.push(sealNote(36, 282, 648, '坑：两种写法的超参不能直接互换——换写法必须联动 η（β = 0.9 时有效步长差 10 倍，式 11）'));
  body.push(cap(36, 326, '读文献或改代码先问一句：η 乘在归一化之前还是之后？混用不报错，复现就悄悄偏了', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 340, body, { label: 'momentum 速度形式与 EMA 形式双通道对照，中间以变量代换 m=(1−β)v、η′=η/(1−β) 桥接，底部提示超参不可直接互换' }).svg();
}

/* ============================================================
 * 2.1 §2（afterHeading）— 最优步长 η*(B) 的两个工作区
 * ============================================================ */
function optimalStep() {
  const UID = 't2a2';
  const body = [];
  body.push(gradDefs(UID, [['area', '#f7edde', '#f3f1ea'], ['small', '#ecf2ec', '#dfe9df'], ['big', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 28, '最优步长 η*(B) = (1/L)·1/(1+B_simple/B)：小 batch 区正比于 B，大 batch 区饱和到 1/L', { size: 12, color: 'var(--ink-soft)' }));

  // 曲线：y = x/(1+x)，x = B/B_simple（对数横轴 0.01..100）
  const OX = 70, OY = 250, XW = 380, YH = 176;
  const px = (x) => OX + ((Math.log10(x) + 2) / 4) * XW;
  const py = (y) => OY - y * YH;
  const pts = [];
  for (let i = 0; i <= 60; i++) {
    const x = Math.pow(10, -2 + (4 * i) / 60);
    pts.push(`${px(x).toFixed(1)} ${py(x / (1 + x)).toFixed(1)}`);
  }
  const d = 'M' + pts.join(' L');
  // 填充沿曲线闭合（曲线下面积），不再留直边三角
  body.push(`<path d="M${OX} ${OY} L${pts.join(' L')} L${px(100).toFixed(1)} ${OY} Z" fill="url(#${UID}-area)" opacity="0.5"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX + XW + 16}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX}" y2="${OY - YH - 16}"/>`);
  body.push(arrowHead(OX + XW + 16, OY, 1, 0));
  body.push(arrowHead(OX, OY - YH - 16, 0, -1));
  body.push(cap(OX + XW + 16, OY + 18, 'B / B_simple（对数）', { size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY - YH - 10, 'η*·L', { mono: true, size: 9.5, anchor: 'end' }));
  [0.01, 0.1, 1, 10, 100].forEach((x) => {
    body.push(`<line class="dia-edge" x1="${px(x)}" y1="${OY - 4}" x2="${px(x)}" y2="${OY + 4}"/>`);
    body.push(cap(px(x), OY + 18, String(x), { mono: true, size: 9, anchor: 'middle' }));
  });
  [0.5, 1].forEach((y) => {
    body.push(`<line x1="${OX}" y1="${py(y)}" x2="${OX + XW}" y2="${py(y)}" stroke="var(--rule)" stroke-width="0.8" stroke-dasharray="3 4"/>`);
    body.push(cap(OX - 8, py(y) + 4, String(y), { mono: true, size: 9, anchor: 'end' }));
  });
  body.push(`<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="2" stroke-linecap="round"/>`);
  body.push(pathPulse(d, { dur: 3.4, delay: 0.3 }));
  // 拐点 B = B_simple
  body.push(`<line class="dia-edge dash" x1="${px(1)}" y1="${OY}" x2="${px(1)}" y2="${py(0.5)}"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="${px(1)}" cy="${py(0.5)}" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(px(1) + 8, py(0.5) + 18, '拐点 B ≈ B_simple', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(px(20), py(0.95) - 10, '饱和 → 1/L', { size: 9.5, anchor: 'middle' }));

  // 右侧两工作区卡
  body.push(dualCard(UID, 'small', 486, 60, 198, 78, '#a9bfa9', '小 batch 区', 'B ≪ B_simple', 'η* ∝ B', 'linear scaling 适用区'));
  body.push(cap(502, 122, 'Goyal：batch 乘 k、lr 乘 k', { size: 9, color: 'var(--ink-faint)' }));
  body.push(dualCard(UID, 'big', 486, 150, 198, 78, '#cf9d92', '大 batch 区', 'B ≫ B_simple', 'η* → 1/L', '加 batch 不再换进展', true));
  body.push(cap(502, 212, '饱和区加 batch 只是白烧算力', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sealNote(36, 288, 648, '「batch 大一倍、step 数减半」只在噪声区近似成立；饱和区里加 batch 几乎不减少所需步数'));
  body.push(cap(36, 332, '拐点量级就是 B_simple（critical batch 的一阶定义）；精确推导与测量见 2.3', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 346, body, { label: '最优步长曲线 η*·L 随 B/B_simple 对数横轴上升并在 1 处饱和，拐点 B≈B_simple，右侧小 batch 区正比 B、大 batch 区饱和 1/L' }).svg();
}

/* ============================================================
 * 2.1 §4（afterHeading）— Nesterov：先外推再求梯
 * ============================================================ */
function nesterovLookahead() {
  const UID = 't2a3';
  const body = [];
  body.push(gradDefs(UID, [['cm', '#eef1f4', '#e2e7ec'], ['nag', '#f7edde', '#f0e1c8'], ['data', '#f3f1ea', '#e7e3d8'], ['brake', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 28, 'Nesterov 与 classical momentum 的唯一差别：梯度在哪个点求——先外推，再求梯', { size: 12, color: 'var(--ink-soft)' }));

  // CM 行
  body.push(cap(36, 58, 'classical momentum（式 12）', { size: 10.5, weight: '650' }));
  const cmx = [36, 250, 470];
  body.push(gradCard(UID, 'data', cmx[0], 70, 150, 46, '#c6c0af', 8));
  body.push(`<text class="dia-title dia-mono" x="${cmx[0] + 75}" y="98" text-anchor="middle" font-size="12">当前点 θ_t</text>`);
  body.push(gradCard(UID, 'cm', cmx[1], 70, 160, 46, '#aebcd2', 8));
  body.push(`<text class="dia-title" x="${cmx[1] + 80}" y="98" text-anchor="middle" font-size="11.5">在 θ_t 求梯度</text>`);
  body.push(gradCard(UID, 'cm', cmx[2], 70, 214, 46, '#aebcd2', 8));
  body.push(`<text class="dia-title dia-mono" x="${cmx[2] + 107}" y="98" text-anchor="middle" font-size="12">θ ← θ + v</text>`);
  body.push(edge([186, 93], [250, 93], { pulse: true, dur: 1.2, uid: UID, eid: 'c0' }));
  body.push(arrowHead(250, 93, 1, 0));
  body.push(edge([410, 93], [470, 93], { pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'c1' }));
  body.push(arrowHead(470, 93, 1, 0));

  // NAG 行
  body.push(cap(36, 150, 'Nesterov（式 13）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(gradCard(UID, 'data', 36, 162, 120, 46, '#c6c0af', 8));
  body.push(`<text class="dia-title dia-mono" x="96" y="190" text-anchor="middle" font-size="12">当前点 θ_t</text>`);
  body.push(gradCard(UID, 'nag', 196, 162, 168, 46, '#cbb98d', 8));
  body.push(`<text class="dia-title dia-mono" x="280" y="184" text-anchor="middle" font-size="11">外推 θ_t + μ·v_t</text>`);
  body.push(`<text class="dia-sub" x="280" y="200" text-anchor="middle" font-size="8.5">动量即将带你去的位置</text>`);
  body.push(gradCard(UID, 'nag', 404, 162, 130, 46, '#cbb98d', 8));
  body.push(`<text class="dia-title" x="469" y="190" text-anchor="middle" font-size="11">在外推点求梯度</text>`);
  body.push(gradCard(UID, 'nag', 574, 162, 110, 46, '#cbb98d', 8));
  body.push(`<text class="dia-title dia-mono" x="629" y="190" text-anchor="middle" font-size="11.5">θ ← θ + v</text>`);
  body.push(edge([156, 185], [196, 185], { pulse: true, dur: 1.2, uid: UID, eid: 'n0' }));
  body.push(arrowHead(196, 185, 1, 0));
  body.push(edge([364, 185], [404, 185], { pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'n1' }));
  body.push(arrowHead(404, 185, 1, 0));
  body.push(edge([534, 185], [574, 185], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'n2' }));
  body.push(arrowHead(574, 185, 1, 0));

  body.push(gradCard(UID, 'brake', 36, 232, 648, 40, '#cf9d92', 8));
  body.push(cap(52, 250, '若即将冲过头（高曲率方向、碗壁反弹前夜），外推点梯度已经反向 → 更新被提前刹车；', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(52, 266, '若动量方向继续对，外推点梯度与当前点渐近一致，两者无差', { size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(36, 296, '代数上（式 14）：NAG 把动量项系数 μ 压到 μ^2、当前梯度项系数 1 抬到 1+μ —— 弱化历史、强化即时修正', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 314, 'PyTorch nesterov=True 实现的就是这个重排；实践差距是二阶小量，理论侧把速率推进到 √κ 量级', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 328, body, { label: 'CM 在当前点求梯度，Nesterov 先外推到 θ_t+μv_t 再求梯度；冲过头时外推点梯度反向提前刹车，代数上动量项 μ→μ^2、梯度项 1→1+μ' }).svg();
}

/* ============================================================
 * 2.1 §5（block 1）— 二次碗截面：GD zigzag vs heavy ball（真实模拟）
 * ============================================================ */
function quadraticBowl() {
  const UID = 't2a1';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));
  const MU = 1, L = 16, KAPPA = L / MU;
  const CX = 264, CY = 184, AX = 180, AY = 45;
  const sx = (u) => CX + u * AX;
  const sy = (v) => CY - v * AY;

  body.push(cap(36, 28, '二次碗截面（H 的两个特征方向）：GD 在碗壁间 zigzag，heavy ball 快方向抵消、慢方向加速', { size: 12, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 30, 44, 470, 268, '#cbb98d', 12));

  [1.5, 1, 0.55, 0.25, 0.08].forEach((c) => {
    body.push(`<ellipse cx="${CX}" cy="${CY}" rx="${(AX * Math.sqrt(c)).toFixed(1)}" ry="${(AY * Math.sqrt(c)).toFixed(1)}" fill="none" stroke="rgb(24 27 32 / 0.16)" stroke-width="1.1"/>`);
  });
  body.push(`<line class="dia-edge" x1="42" y1="${CY}" x2="492" y2="${CY}"/>`);
  body.push(arrowHead(496, CY, 1, 0));
  body.push(`<line class="dia-edge" x1="${CX}" y1="300" x2="${CX}" y2="60"/>`);
  body.push(arrowHead(CX, 56, 0, -1));
  body.push(cap(490, CY + 18, '慢方向（曲率 μ）', { size: 9.5, anchor: 'end' }));
  body.push(cap(CX + 10, 66, '快方向（曲率 L = κμ）', { size: 9.5 }));
  body.push(`<circle cx="${CX}" cy="${CY}" r="5" fill="var(--seal)"/>`);
  body.push(cap(CX + 12, CY - 10, 'θ*', { mono: true, size: 11, color: 'var(--seal-deep)', weight: '650' }));

  const etaG = 2 / (L + MU);
  const u0 = 0.62, v0 = 0.245;
  const gd = [[u0, v0]];
  for (let t = 1; t <= 20; t++) {
    const [uu, vv] = gd[t - 1];
    gd.push([(1 - etaG * MU) * uu, (1 - etaG * L) * vv]);
  }
  const gdPath = 'M' + gd.map(([u, v]) => `${sx(u).toFixed(1)} ${sy(v).toFixed(1)}`).join(' L');
  body.push(`<path class="dia-edge strong" d="${gdPath}"/>`);
  body.push(pathPulse(gdPath, { dur: 4.6, delay: 0.3 }));

  const sq = Math.sqrt(KAPPA);
  const beta = Math.pow((sq - 1) / (sq + 1), 2);
  const etaH = 4 / Math.pow(Math.sqrt(L) + Math.sqrt(MU), 2);
  const step = (em, em1, lam) => (1 + beta - etaH * lam) * em - beta * em1;
  const hb = [[u0, v0]];
  let [um, um1] = [u0, u0], [vm, vm1] = [v0, v0];
  for (let t = 1; t <= 10; t++) {
    const un = step(um, um1, MU), vn = step(vm, vm1, L);
    hb.push([un, vn]);
    [um, um1] = [un, um]; [vm, vm1] = [vn, vm];
  }
  const hbPath = 'M' + hb.map(([u, v]) => `${sx(u).toFixed(1)} ${sy(v).toFixed(1)}`).join(' L');
  body.push(`<path d="${hbPath}" fill="none" stroke="var(--seal)" stroke-width="1.8" stroke-linecap="round"/>`);
  body.push(pathPulse(hbPath, { dur: 2.6, delay: 0.9 }));

  // 右栏图例 + 步数对比
  body.push(`<line x1="524" y1="66" x2="556" y2="66" class="dia-edge strong"/>`);
  body.push(cap(564, 70, 'GD（η* = 2/(L+μ)）', { mono: true, size: 9.5 }));
  body.push(`<line x1="524" y1="88" x2="556" y2="88" stroke="var(--seal)" stroke-width="1.8"/>`);
  body.push(cap(564, 92, 'heavy ball（式 20 最优）', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(524, 122, 'ρ_GD = (κ−1)/(κ+1)', { mono: true, size: 10 }));
  body.push(cap(524, 138, '≈ 1 − 2/κ', { mono: true, size: 10 }));
  body.push(cap(524, 162, 'ρ_HB = (√κ−1)/(√κ+1)', { mono: true, size: 10, color: 'var(--seal-deep)' }));
  body.push(cap(524, 178, '≈ 1 − 2/√κ —— 条件数开方', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(cap(524, 208, '步数（误差压到 10^-^6）', { size: 9.5 }));
  // 步数条（对数刻度，显式标注）
  const steps = [['κ=10^2 GD', 691, '#c9c4b8'], ['κ=10^2 HB', 69, 'var(--seal)'], ['κ=10^4 GD', 69078, '#c9c4b8'], ['κ=10^4 HB', 691, 'var(--seal)']];
  steps.forEach(([lab, v, c], i) => {
    const y = 220 + i * 22;
    const w = Math.log10(v) * 14.5;
    body.push(cap(524, y + 11, lab, { mono: true, size: 8.5 }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="596" y="${y}" width="${w.toFixed(1)}" height="13" rx="3" fill="${c}"/>`);
    body.push(cap(596 + w + 6, y + 11, String(v), { mono: true, size: 8.5 }));
  });
  body.push(cap(524, 314, '条长 ∝ log10(步数)', { size: 8, color: 'var(--ink-faint)' }));

  body.push(cap(36, 336, 'GD：步长被快方向压住（η ≤ 2/L 才不发散），慢方向每步只缩 ≈ 1 − 2/κ；heavy ball：快方向符号交替自相抵消、慢方向同号累加', { size: 9.5 }));
  body.push(cap(36, 354, '示意碗 κ = 16（为可读性取的压扁比）；轨迹为式 (1)(17) 最优调参下的真实模拟，速率公式与步数为原文数值', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 366, body, { label: '二次碗截面 GD 轨迹 zigzag 缓慢推进、heavy ball 平滑加速直达最优点，右栏速率公式与步数对数条 691→69、69078→691' }).svg();
}

/* ============================================================
 * 2.1 §6（afterHeading）— momentum × 噪声：累积面与降噪面
 * ============================================================ */
function noiseTwoFaces() {
  const UID = 't2a4';
  const body = [];
  body.push(gradDefs(UID, [['acc', '#f8ebe6', '#f1d8cf'], ['den', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(cap(36, 28, 'momentum 对噪声有两面：缓冲区存量被放大，但单位有效步长注入的噪声被压低', { size: 12, color: 'var(--ink-soft)' }));

  // 左：累积面
  body.push(gradCard(UID, 'acc', 36, 52, 316, 176, '#cf9d92'));
  body.push(cap(52, 74, '累积面（缓冲区存量）', { size: 11, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 92, 'Cov(v 稳态) = Σ / [B(1−β^2)]，放大 1/(1−β^2) 倍', { mono: true, size: 9 }));
  [['β = 0.9', 5.26], ['β = 0.99', 50]].forEach(([lab, v], i) => {
    const y = 108 + i * 40;
    body.push(cap(52, y + 12, lab, { mono: true, size: 9.5 }));
    const w = (v / 50) * 200;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="120" y="${y}" width="${Math.max(3, w).toFixed(1)}" height="16" rx="3" fill="url(#${UID}-seal)"/>`);
    body.push(cap(120 + Math.max(3, w) + 8, y + 12, `${v}×`, { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 200, '只看这一面，momentum 是噪声的蓄水池', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(52, 216, '条长按线性比例（50× 为满格）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：降噪面
  body.push(gradCard(UID, 'den', 368, 52, 316, 176, '#a9bfa9'));
  body.push(cap(384, 74, '降噪面（单位有效步长注入）', { size: 11, weight: '650' }));
  body.push(cap(384, 92, '相对裸 SGD 只剩 (1−β)/(1+β)', { mono: true, size: 9 }));
  [['裸 SGD', 1], ['β = 0.9', 1 / 19], ['β = 0.95', 1 / 39], ['β = 0.99', 1 / 199]].forEach(([lab, v], i) => {
    const y = 106 + i * 28;
    body.push(cap(384, y + 11, lab, { mono: true, size: 9 }));
    const w = v * 180;
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="452" y="${y}" width="${Math.max(2, w).toFixed(1)}" height="13" rx="3" fill="${i === 0 ? '#c9c4b8' : '#a9bfa9'}"/>`);
    const txt = i === 0 ? '1' : `1/${[19, 39, 199][i - 1]}`;
    body.push(cap(452 + Math.max(2, w) + 8, y + 11, txt, { mono: true, size: 9 }));
  });
  body.push(cap(384, 216, '条长按线性比例（裸 SGD = 1 为满格）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 248, 648, '权重和（≈1/(1−β)）以平方进入有效步长，权重平方和（1/(1−β^2)）进入噪声——前者长得更快，信噪比更高'));
  body.push(cap(36, 292, '同一个旋钮 β：视野 1/(1−β) 步、噪声注入 (1−β)/(1+β)、信息滞后 β/(1−β) 步（β=0.9 滞后 9 步）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 310, '代价在偏差侧：方向快速转弯的阶段（warmup 结束、schedule 切换），滞后直接拖慢响应', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 324, body, { label: 'momentum 噪声两面：左累积面放大 1/(1−β^2)（5.26×、50×），右降噪面注入只剩 (1−β)/(1+β)（1/19、1/39、1/199），底部同一旋钮 β' }).svg();
}

/* ============================================================
 * 2.2 §2（block 0）— Adam 双通道汇合；L2 与 AdamW 两条 λθ 支路
 * ============================================================ */
function adamChannels() {
  const UID = 't2b';
  const body = [];
  body.push(gradDefs(UID, [['m', '#f7edde', '#f0e1c8'], ['v', '#eef1f4', '#e2e7ec'], ['corr', '#ecf0f6', '#dfe6ef'], ['upd', '#f8ebe6', '#f1d8cf'], ['l2', '#f5efe2', '#ece0c8'], ['aw', '#ecf2ec', '#dfe9df'], ['data', '#f3f1ea', '#e7e3d8']]));
  body.push(cap(36, 28, 'Adam = 双通道矩估计 + 逐坐标归一；L2 与 AdamW 的差别只在 λθ 走哪条路（Prop 2）', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 11.5) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 4)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="9">${sub}</text>`);
  };
  card('data', 36, 130, 84, 48, '#c6c0af', 'g_t', null, 13);
  card('m', 196, 56, 224, 48, '#cbb98d', 'm ← β1·m + (1−β1)·g', '一阶矩（EMA）');
  card('v', 196, 168, 224, 48, '#aebcd2', 'v ← β2·v + (1−β2)·g⊙g', '二阶原始矩（非方差）');
  card('corr', 480, 56, 204, 48, '#aebcd2', 'm̂ = m/(1−β1^t)', '偏差校正');
  card('corr', 480, 168, 204, 48, '#aebcd2', 'v̂ = v/(1−β2^t)', '偏差校正');
  card('upd', 430, 262, 254, 56, '#cf9d92', 'θ ← θ·(1−ηλ) − η·m̂/(√v̂ + ε)', 'wd 直通参数 · 梯度项逐坐标归一', 11);

  body.push(edge([78, 130], [196, 80], { pulse: true, dur: 1.4, uid: UID, eid: 'a' }));
  body.push(arrowHead(196, 80, 1, 0));
  body.push(edge([120, 154], [196, 192], { pulse: true, dur: 1.4, delay: 0.2, uid: UID, eid: 'b' }));
  body.push(arrowHead(196, 192, 1, 0));
  body.push(edge([420, 80], [480, 80], { pulse: true, dur: 1.2, delay: 0.4, uid: UID, eid: 'c' }));
  body.push(arrowHead(480, 80, 1, 0));
  body.push(edge([420, 192], [480, 192], { pulse: true, dur: 1.2, delay: 0.6, uid: UID, eid: 'd' }));
  body.push(arrowHead(480, 192, 1, 0));
  // m̂ → 更新卡：绕 v̂ 卡右缘外侧下行，避免灰线压过 v̂ 公式
  const mhatD = 'M684 80 H 700 V 240 H 660 V 262';
  body.push(`<path class="dia-edge" d="${mhatD}"/>`);
  body.push(pathPulse(mhatD, { dur: 1.4, delay: 0.9 }));
  body.push(arrowHead(660, 262, 0, 1));
  body.push(edge([582, 216], [600, 262], { pulse: true, dur: 1.4, delay: 1.05, uid: UID, eid: 'f' }));
  body.push(arrowHead(600, 262, 0, 1));

  // L2 支路
  card('l2', 36, 56, 130, 40, '#cbb98d', 'L2：g += λθ', '式 (8)', 11);
  body.push(`<path class="dia-edge dash" d="M101 96 V 130"/>`);
  body.push(arrowHead(101, 130, 0, 1));
  body.push(cap(132, 116, 'λθ 进 m、v 两通道，被 √v̂ 逐坐标缩放', { size: 9, color: 'var(--seal-deep)' }));
  // AdamW 支路
  card('aw', 150, 268, 230, 44, '#a9bfa9', 'AdamW：θ ← θ·(1−ηλ)', '式 (9)：λθ 不经过 m / v / √v̂', 11);
  body.push(edge([380, 290], [430, 290], { pulse: true, dur: 1.5, delay: 1.3, uid: UID, eid: 'h', strong: true }));
  body.push(arrowHead(430, 290, 1, 0));

  body.push(sealNote(36, 336, 648, 'torch 实现的分岔只有一行：param.mul_(1 − lr·wd)（AdamW）vs grad.add(param)（L2）—— §9 源码逐行讲解'));
  return scene(720, 376, body, { label: 'Adam 的 m/v 双通道经偏差校正汇合更新；L2 把 λθ 混进梯度通道被 √v̂ 缩放，AdamW 让 λθ 直通参数' }).svg();
}

/* ============================================================
 * 2.2 §3（afterHeading）— bias correction：权重和 1−β^t 与两个时标
 * ============================================================ */
function biasCorrection() {
  const UID = 't2b2';
  const body = [];
  body.push(gradDefs(UID, [['area', '#f7edde', '#f3f1ea'], ['fast', '#ecf2ec', '#dfe9df'], ['slow', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 28, '零初始化让 EMA 权重和只有 1−β^t（不是 1）；除以它补回缺的那块，两个 β 的校正时标差两个数量级', { size: 12, color: 'var(--ink-soft)' }));

  // 曲线 1−β^t vs t（对数横轴 1..2000）
  const OX = 70, OY = 244, XW = 380, YH = 168;
  const px = (t) => OX + (Math.log10(t) / 3.3) * XW;
  const py = (y) => OY - y * YH;
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX + XW + 16}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX}" y2="${OY - YH - 14}"/>`);
  body.push(arrowHead(OX + XW + 16, OY, 1, 0));
  body.push(arrowHead(OX, OY - YH - 14, 0, -1));
  body.push(cap(OX + XW + 16, OY + 34, '步数 t（对数）', { size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY - YH - 8, '1−β^t', { mono: true, size: 9.5, anchor: 'end' }));
  [1, 10, 100, 1000].forEach((t) => {
    body.push(`<line class="dia-edge" x1="${px(t)}" y1="${OY - 4}" x2="${px(t)}" y2="${OY + 4}"/>`);
    body.push(cap(px(t), OY + 18, String(t), { mono: true, size: 9, anchor: 'middle' }));
  });
  [0.5, 1].forEach((y) => {
    body.push(`<line x1="${OX}" y1="${py(y)}" x2="${OX + XW}" y2="${py(y)}" stroke="var(--rule)" stroke-width="0.8" stroke-dasharray="3 4"/>`);
    body.push(cap(OX - 8, py(y) + 4, String(y), { mono: true, size: 9, anchor: 'end' }));
  });
  const curve = (b) => {
    const p = [];
    for (let i = 0; i <= 66; i++) {
      const t = Math.pow(10, (3.3 * i) / 66);
      p.push(`${px(t).toFixed(1)} ${py(1 - Math.pow(b, t)).toFixed(1)}`);
    }
    return 'M' + p.join(' L');
  };
  const d1 = curve(0.9), d2 = curve(0.999);
  body.push(`<path d="${d1}" fill="none" stroke="#a9bfa9" stroke-width="2"/>`);
  body.push(`<path d="${d2}" fill="none" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(pathPulse(d1, { dur: 3.2, delay: 0.2 }));
  body.push(pathPulse(d2, { dur: 3.2, delay: 0.8 }));
  body.push(cap(px(60), py(0.995) - 10, 'β1=0.9：约 50 步消化完', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(200, 150, 'β2=0.999：约 1000 步才过六成', { size: 9, color: 'var(--seal-deep)' }));

  // 右侧首步算例
  body.push(dualCard(UID, 'slow', 486, 60, 198, 70, '#cf9d92', '首步不校正', 'β2=0.999', '偏大 3.16×', '0.1/√0.001', true));
  body.push(dualCard(UID, 'fast', 486, 142, 198, 70, '#a9bfa9', '首步不校正', 'β2=0.95', '偏小 0.447×', '0.1/√0.05'));
  body.push(cap(486, 232, '校正把首步固定为 η·sign(g1)，与 β 无关', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 282, 648, '权重和缺的那块 β^t 正是零初始化占掉的份额；非零先验拿不到（梯度尺度事先未知），零初始化 + 显式除法是标准做法'));
  body.push(cap(36, 326, '校正只修均值、不修方差；早期 v̂ 的方差问题才是显式 warmup 的对象（2.3 §2）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 340, body, { label: 'bias correction 曲线 1−β^t 随 t 上升，β1=0.9 约 50 步、β2=0.999 约 1000 步；首步不校正偏大 3.16 倍或偏小 0.447 倍' }).svg();
}

/* ============================================================
 * 2.2 §5（afterHeading）— Reddi 反例三步循环：Adam vs AMSGrad
 * ============================================================ */
function reddiCycle() {
  const UID = 't2b3';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['good', '#ecf2ec', '#dfe9df'], ['step', '#f3f1ea', '#e7e3d8']]));
  body.push(cap(36, 28, 'Reddi 反例（C=3，β2=0.1）：每三步一次大梯度，Adam 净漂移走向最坏点，AMSGrad 把分母钉住后回归', { size: 12, color: 'var(--ink-soft)' }));

  const cycle = (y, g, stroke, steps, net, netColor, verdict) => {
    body.push(gradCard(UID, g, 36, y, 648, 92, stroke));
    steps.forEach(([t, v, d], i) => {
      const x = 52 + i * 168;
      body.push(gradCard(UID, 'step', x, y + 14, 156, 40, '#c6c0af', 6));
      body.push(`<text class="dia-sub dia-mono" x="${x + 78}" y="${y + 30}" text-anchor="middle" font-size="9">${t}</text>`);
      body.push(`<text class="dia-sub dia-mono" x="${x + 78}" y="${y + 46}" text-anchor="middle" font-size="9">${v} → 位移 ${d}</text>`);
      if (i < 2) { body.push(edge([x + 156, y + 34], [x + 168, y + 34], { uid: UID, eid: `e${y}${i}`, arrow: false })); body.push(arrowHead(x + 168, y + 34, 1, 0)); }
    });
    body.push(cap(606, y + 34, net, { mono: true, size: 11, anchor: 'middle', color: netColor, weight: '650' }));
    body.push(cap(52, y + 76, verdict, { size: 9.5, color: netColor }));
  };
  body.push(cap(36, 56, 'Adam：v 随大梯度起伏', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  cycle(66, 'bad', '#cf9d92',
    [['大梯度 g=+3', 'v≈8.1', '−1.05α'], ['小梯度 g=−1', 'v=1.71', '+0.76α'], ['小梯度 g=−1', 'v≈1.07', '+0.97α']],
    '+0.68α', 'var(--seal-deep)', '净漂移为正 → 稳定走向 x=+1（可行域内最坏的点），平均 regret 不趋零');
  body.push(cap(36, 186, 'AMSGrad：v̂max 钉在 8.1，分母只增不减', { size: 10.5, weight: '650' }));
  cycle(196, 'good', '#a9bfa9',
    [['大梯度 g=+3', 'vmax=8.1', '−1.05α'], ['小梯度 g=−1', 'vmax=8.1', '+0.35α'], ['小梯度 g=−1', 'vmax=8.1', '+0.35α']],
    '−0.35α', 'var(--ink-soft)', '净漂移为负 → 回归 x*=−1，逐坐标有效 lr 单调不增，平均 regret 以 O(1/√T) 收敛');

  body.push(sealNote(36, 306, 648, '病根：罕见大梯度被自己贡献的 v 除掉，量级信息被归一化抹掉只留符号；任何 β1<√β2 的常数组合都治不好，只能换算法'));
  return scene(720, 346, body, { label: 'Reddi 反例三步循环：Adam 位移 −1.05α/+0.76α/+0.97α 净 +0.68α 走向最坏点，AMSGrad 分母钉 8.1 净 −0.35α 回归最优' }).svg();
}

/* ============================================================
 * 2.2 §6（afterHeading）— L2 vs AdamW：相对衰减率的 1000 倍落差
 * ============================================================ */
function decayDisparity() {
  const UID = 't2b4';
  const body = [];
  body.push(gradDefs(UID, [['bad', '#f8ebe6', '#f1d8cf'], ['good', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228']]));
  body.push(cap(36, 28, '同一个正则系数，L2 路径下小梯度坐标的相对衰减是大梯度坐标的 1000 倍；AdamW 还原成单一相对率', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 48, '算例：η=3×10^-^4、λ′=0.1，两坐标 θ=1，历史尺度 v̂1=1、v̂2=10^-^6', { size: 9.5, color: 'var(--ink-faint)' }));

  // 左：Adam+L2
  body.push(gradCard(UID, 'bad', 36, 62, 316, 168, '#cf9d92'));
  body.push(cap(52, 84, 'Adam + L2：衰减被 √v̂ 逐坐标除', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 102, '相对衰减率 = ηλ′/(√v̂+ε)', { mono: true, size: 9 }));
  [['大梯度坐标 v̂=1', 3e-5, '3×10^-^5'], ['小梯度坐标 v̂=10^-^6', 3e-2, '3×10^-^2']].forEach(([lab, v, txt], i) => {
    const y = 116 + i * 44;
    body.push(cap(52, y + 11, lab, { mono: true, size: 9 }));
    const w = (v / 3e-2) * 230;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="52" y="${y + 16}" width="${Math.max(2, w).toFixed(1)}" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
    body.push(cap(52 + Math.max(2, w) + 8, y + 27, txt, { mono: true, size: 9, color: 'var(--seal-deep)' }));
  });
  body.push(cap(52, 214, '线性比例：3×10^-^5 仅 0.23px（以 2px 下限显示）', { size: 8, color: 'var(--ink-faint)' }));

  // 右：AdamW
  body.push(gradCard(UID, 'good', 368, 62, 316, 168, '#a9bfa9'));
  body.push(cap(384, 84, 'AdamW：解耦，同一相对衰减率', { size: 10.5, weight: '650' }));
  body.push(cap(384, 102, '相对衰减率 = ηλ（与梯度历史无关）', { mono: true, size: 9 }));
  [['大梯度坐标', '3×10^-^5'], ['小梯度坐标', '3×10^-^5']].forEach(([lab, txt], i) => {
    const y = 116 + i * 44;
    body.push(cap(384, y + 11, lab, { mono: true, size: 9 }));
    body.push(`<rect class="sig-bar" style="--i:${(0.2 + i * 0.15).toFixed(2)}" x="384" y="${y + 16}" width="2" height="14" rx="1" fill="#a9bfa9"/>`);
    body.push(cap(394, y + 27, txt, { mono: true, size: 9 }));
  });
  body.push(cap(384, 214, '两坐标同为 3×10^-^5（图中 2px 下限）', { size: 8, color: 'var(--ink-faint)' }));

  body.push(`<g filter="url(#${UID}-sh)"><rect x="290" y="240" width="140" height="34" rx="8" fill="url(#${UID}-seal)"/></g>`);
  body.push(cap(360, 262, '相差 1000 倍', { size: 13, anchor: 'middle', color: 'var(--paper-raised)', weight: '650' }));
  body.push(cap(36, 296, '「L2 对自适应优化器不是均匀正则」不是修辞，就是这个除法；AdamW 把 λ 还原成单一的相对衰减率', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 314, 'L2 的衰减力还自带 EMA 滞后、并污染二阶矩（交叉项抬高 √v̂）——四层扭曲详见正文', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 328, body, { label: 'L2 路径相对衰减率大梯度坐标 3×10^-^5 对小梯度坐标 3×10^-^2 相差 1000 倍，AdamW 两坐标同为 3×10^-^5' }).svg();
}

/* ============================================================
 * 2.3 §3（block 0）— WSD vs cosine 两条 LR 曲线
 * ============================================================ */
function lrSchedules() {
  const UID = 't2c';
  const body = [];
  body.push(gradDefs(UID, [['panel', '#fbf7ef', '#f4ecdd']]));
  const OX = 80, OY = 250, X1 = 660;
  const W = 170, T = 420, S = 600;
  const ey = (eta) => OY - eta * 180;
  body.push(cap(36, 28, 'η_t = η_max·s(t) 的两个家族：WSD 把预算决策推迟到 decay 段开始前；cosine 把预算写死在曲线里', { size: 12, color: 'var(--ink-soft)' }));
  body.push(gradCard(UID, 'panel', 36, 44, 648, 240, '#cbb98d', 12));

  body.push(`<line class="dia-edge" x1="${OX}" y1="56" x2="${OX}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge" x1="${OX}" y1="${OY}" x2="${X1}" y2="${OY}"/>`);
  body.push(arrowHead(OX, 52, 0, -1));
  body.push(arrowHead(X1 + 4, OY, 1, 0));
  body.push(cap(OX - 8, 62, 'η/η_max', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, ey(1) + 4, '1.0', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, ey(0.1) + 4, '0.1', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY + 4, '0', { mono: true, size: 9.5, anchor: 'end' }));
  body.push(`<line x1="${OX}" y1="${ey(0.1)}" x2="${X1}" y2="${ey(0.1)}" stroke="var(--rule)" stroke-width="0.8" stroke-dasharray="3 4"/>`);
  body.push(cap(X1, ey(0.1) - 6, 'η_min ≈ 10%', { mono: true, size: 9, anchor: 'end', color: 'var(--ink-faint)' }));
  [[OX, '0'], [W, 'W'], [T, 'T'], [S, 'S']].forEach(([x, l]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="${OY - 4}" x2="${x}" y2="${OY + 4}"/>`);
    body.push(cap(x, OY + 18, l, { mono: true, size: 9.5, anchor: 'middle' }));
  });
  body.push(cap((OX + W) / 2, OY + 34, 'warmup', { size: 9.5, anchor: 'middle' }));
  body.push(cap((W + T) / 2, OY + 34, 'stable（WSD 独有）', { size: 9.5, anchor: 'middle' }));
  body.push(cap((T + S) / 2, OY + 34, 'decay', { size: 9.5, anchor: 'middle' }));

  const wsd = `M${OX} ${OY} L${W} ${ey(1)} L${T} ${ey(1)} C${T + 60} ${ey(1) - 4}, ${S - 80} ${ey(0.35)}, ${S} ${ey(0.1)}`;
  body.push(`<path class="dia-edge strong" d="${wsd}"/>`);
  body.push(pathPulse(wsd, { dur: 4.2, delay: 0.3, r: 3.6 }));
  body.push(`<path d="M${T} ${ey(1)} L${T + 120} ${ey(1)}" class="dia-edge dash"/>`);
  body.push(cap(T + 66, ey(1) - 10, 'stable 可任意延长', { size: 9, anchor: 'middle' }));
  body.push(cap((W + T) / 2 - 40, ey(1) - 12, 'WSD（梯形）', { size: 10, anchor: 'middle', weight: '650' }));

  body.push(`<path d="M${OX + 2} ${OY} L${W + 2} ${ey(1) + 2}" stroke="var(--seal)" stroke-width="1.6" fill="none" stroke-dasharray="4 4" opacity="0.7"/>`);
  const cosPts = [];
  for (let i = 0; i <= 28; i++) {
    const t = W + ((S - W) * i) / 28;
    const eta = 0.1 + 0.45 * (1 + Math.cos((Math.PI * (t - W)) / (S - W)));
    cosPts.push(`${t.toFixed(1)} ${ey(eta).toFixed(1)}`);
  }
  const cosD = 'M' + cosPts.join(' L');
  body.push(`<path d="${cosD}" fill="none" stroke="var(--seal)" stroke-width="1.8" stroke-linecap="round"/>`);
  body.push(pathPulse(cosD, { dur: 4.2, delay: 1.2, r: 3.6 }));
  body.push(cap(470, 150, 'cosine（T = S）', { size: 10, color: 'var(--seal-deep)', weight: '650' }));

  body.push(cap(36, 306, '两条曲线共用 warmup 段（cosine 侧以朱砂虚线画出）；WSD 的 decay 一开始 loss 骤降、追平同 token 数 cosine（MiniCPM 风洞）', { size: 9.5 }));
  body.push(sealNote(36, 320, 648, 'decay 段占总 token 约 10% 足够、2.5% 不足；收尾：GPT-3 / Llama-2 收到峰值 10%，OLMo 2 mid-training 线性收到 0'));
  return scene(720, 360, body, { label: 'WSD 梯形稳定段可任意延长、cosine 在 S 处收到 η_min，共用 warmup，底部 decay 10% 足够与收尾两派' }).svg();
}

/* ============================================================
 * 2.3 §2（afterHeading）— RAdam：早期 v̂ 方差与修正因子 r_t
 * ============================================================ */
function radamWarmup() {
  const UID = 't2c2';
  const body = [];
  body.push(gradDefs(UID, [['danger', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));
  body.push(cap(36, 28, 'warmup 是方差缩减：早期 v̂ 只由个位数样本构成，1/√v̂ 是高方差随机变量；RAdam 用 r_t 把它解析地截断', { size: 12, color: 'var(--ink-soft)' }));

  const OX = 70, OY = 240, XW = 400, YH = 160;
  const TMAX = 30;
  const px = (t) => OX + (t / TMAX) * XW;
  const py = (r) => OY - r * YH;
  // 危险区 t<=4
  body.push(`<rect x="${OX}" y="${OY - YH}" width="${px(4.6) - OX}" height="${YH}" fill="url(#${UID}-danger)" opacity="0.6"/>`);
  body.push(cap(px(2.3), OY - YH + 16, 'ρ≤4', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(px(2.3), OY - YH + 30, '方差发散', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX + XW + 16}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX}" y2="${OY - YH - 14}"/>`);
  body.push(arrowHead(OX + XW + 16, OY, 1, 0));
  body.push(arrowHead(OX, OY - YH - 14, 0, -1));
  body.push(cap(OX + XW + 16, OY + 34, '步数 t', { size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY - YH - 8, 'r_t', { mono: true, size: 9.5, anchor: 'end' }));
  [5, 10, 20, 30].forEach((t) => {
    body.push(`<line class="dia-edge" x1="${px(t)}" y1="${OY - 4}" x2="${px(t)}" y2="${OY + 4}"/>`);
    body.push(cap(px(t), OY + 18, String(t), { mono: true, size: 9, anchor: 'middle' }));
  });
  [0.5, 1].forEach((r) => {
    body.push(`<line x1="${OX}" y1="${py(r)}" x2="${OX + XW}" y2="${py(r)}" stroke="var(--rule)" stroke-width="0.8" stroke-dasharray="3 4"/>`);
    body.push(cap(OX - 8, py(r) + 4, String(r), { mono: true, size: 9, anchor: 'end' }));
  });
  const rhoInf = (b) => 2 / (1 - b) - 1;
  const rhoT = (b, t) => rhoInf(b) - (2 * t * Math.pow(b, t)) / (1 - Math.pow(b, t));
  const rT = (b, t) => {
    const rt = rhoT(b, t), ri = rhoInf(b);
    if (rt <= 4) return 0;
    return Math.sqrt(((rt - 4) * (rt - 2) * ri) / ((ri - 4) * (ri - 2) * rt));
  };
  const mk = (b) => {
    const p = [];
    for (let t = 1; t <= TMAX; t++) p.push(`${px(t).toFixed(1)} ${py(Math.min(1, rT(b, t))).toFixed(1)}`);
    return 'M' + p.join(' L');
  };
  const d999 = mk(0.999), d95 = mk(0.95);
  body.push(`<path d="${d999}" fill="none" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(`<path d="${d95}" fill="none" stroke="#a9bfa9" stroke-width="2"/>`);
  body.push(pathPulse(d999, { dur: 3.0, delay: 0.3 }));
  body.push(pathPulse(d95, { dur: 3.0, delay: 0.7 }));
  // linear warmup 参考
  body.push(`<path d="M${OX} ${OY} L${px(20)} ${py(1)}" stroke="var(--ink-faint)" stroke-width="1.4" stroke-dasharray="5 4" fill="none"/>`);
  body.push(cap(px(21), py(1) - 6, 'linear warmup 形状 min(t,W)/W', { size: 9, color: 'var(--ink-faint)' }));

  body.push(`<line x1="500" y1="70" x2="532" y2="70" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(cap(540, 74, 'β2=0.999（r10≈0.049）', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(`<line x1="500" y1="92" x2="532" y2="92" stroke="#a9bfa9" stroke-width="2"/>`);
  body.push(cap(540, 96, 'β2=0.95（r10≈0.348）', { mono: true, size: 9 }));
  body.push(cap(500, 126, 'ρ_t≤4 时关闭自适应项，', { size: 9.5 }));
  body.push(cap(500, 142, '退化为 SGD-momentum；', { size: 9.5 }));
  body.push(cap(500, 158, 'ρ_t>4 时乘修正因子 r_t，', { size: 9.5 }));
  body.push(cap(500, 174, '从 0 单调升到 1', { size: 9.5 }));
  body.push(cap(500, 204, '小 β2 的 r_t 上来更快', { size: 9.5, color: 'var(--ink-soft)' }));
  body.push(cap(500, 220, '（2.2 §7 缩短记忆窗的另一面）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 278, 648, '实践中 LLM 预训练照旧用显式 warmup（千步级）而不是 RAdam：RAdam 只是把响应自动化，没有改变 v̂ 的测量事实'));
  body.push(cap(36, 322, 'warmup 的另一半理由在架构侧：Post-LN 初始化梯度近输出端大，单一全局 lr 需要时变近似（models 2.7 §5）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 336, body, { label: 'RAdam 修正因子 r_t 随步数上升，β2=0.999 慢、0.95 快，前 4 步 ρ≤4 方差发散关闭自适应，虚线为 linear warmup 形状' }).svg();
}

/* ============================================================
 * 2.3 §5（afterHeading）— critical batch：步数-样本权衡双曲线
 * ============================================================ */
function criticalBatch() {
  const UID = 't2c3';
  const body = [];
  body.push(gradDefs(UID, [['area', '#f7edde', '#f3f1ea'], ['card', '#eef1f4', '#e2e7ec']]));
  body.push(cap(36, 28, 'critical batch 是「再加 batch、效率折半」的量级：步数 S 与样本数 E 的权衡双曲线，拐点 B_crit ≈ B_noise', { size: 12, color: 'var(--ink-soft)' }));

  // 双曲线 S/S_min = 1 + 1/(E/E_min − 1)
  const OX = 80, OY = 248, XW = 380, YH = 176;
  const px = (e) => OX + ((e - 1) / 7) * XW;
  const py = (s) => OY - (Math.min(s, 6) / 6) * YH;
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX + XW + 16}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX}" y2="${OY - YH - 14}"/>`);
  body.push(arrowHead(OX + XW + 16, OY, 1, 0));
  body.push(arrowHead(OX, OY - YH - 14, 0, -1));
  body.push(cap(OX + XW + 16, OY + 34, 'E / E_min', { size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY - YH - 8, 'S / S_min', { size: 9.5, anchor: 'end' }));
  [1, 2, 4, 8].forEach((e) => {
    body.push(`<line class="dia-edge" x1="${px(e)}" y1="${OY - 4}" x2="${px(e)}" y2="${OY + 4}"/>`);
    body.push(cap(px(e), OY + 18, String(e), { mono: true, size: 9, anchor: 'middle' }));
  });
  [1, 2, 4, 6].forEach((s) => {
    body.push(`<line x1="${OX}" y1="${py(s)}" x2="${OX + XW}" y2="${py(s)}" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3 4"/>`);
    body.push(cap(OX - 8, py(s) + 4, String(s), { mono: true, size: 9, anchor: 'end' }));
  });
  const pts = [];
  for (let i = 0; i <= 70; i++) {
    const e = 1.08 + (7 * i) / 70;
    const s = 1 + 1 / (e - 1);
    pts.push(`${px(e).toFixed(1)} ${py(s).toFixed(1)}`);
  }
  const d = 'M' + pts.join(' L');
  body.push(`<path d="${d}" fill="none" stroke="var(--ink)" stroke-width="2"/>`);
  body.push(pathPulse(d, { dur: 3.4, delay: 0.3 }));
  // 渐近线
  body.push(`<line class="dia-edge dash" x1="${px(1)}" y1="${OY}" x2="${px(1)}" y2="${OY - YH}"/>`);
  body.push(cap(px(1) + 40, OY - YH + 12, 'E_min（样本最少）', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(px(7.5), py(1) - 20, 'S_min（步数最少）', { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
  // 拐点 B_crit = E_min/S_min（e=2,s=2 平衡点）
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="${px(2)}" cy="${py(2)}" r="4.5" fill="var(--seal)"/></g>`);
  body.push(cap(px(2) + 10, py(2) - 8, 'B_crit = E_min/S_min ≈ B_noise', { size: 9.5, color: 'var(--seal-deep)' }));

  body.push(dualCard(UID, 'card', 486, 60, 198, 74, '#aebcd2', '小 batch 区', 'B ≪ B_noise', '进展 ∝ B', 'linear scaling 近似'));
  body.push(dualCard(UID, 'card', 486, 146, 198, 74, '#aebcd2', '大 batch 区', 'B ≫ B_noise', '饱和', '加 batch 只浪费算力'));
  body.push(cap(486, 240, '测量：两 batch 梯度范数即可解出 B_simple', { size: 9, color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 286, 648, '噪声尺度随训练漂移：loss 越低 B_crit 越大（可涨一个数量级），所以 batch ramp 与 lr decay 常在同一阶段——都是降温度'));
  body.push(cap(36, 330, '单步局部最优不保证全程最优；batch 决策被 token 预算与算力预算联合约束（原文六条 caveat 之 (1)(4)）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 344, body, { label: 'critical batch 权衡双曲线 S/S_min 对 E/E_min，拐点 B_crit=E_min/S_min≈B_noise，右侧两工作区，底部噪声尺度漂移' }).svg();
}

/* ============================================================
 * 2.4 §6（block 0）— 稳定原语 placement：七站截面 + 监控总线
 * ============================================================ */
function stabilityPlacement() {
  const UID = 't2d';
  const body = [];
  body.push(gradDefs(UID, [['station', '#eef1f4', '#e2e7ec'], ['guard', '#f5efe2', '#ece0c8'], ['bus', '#f8ebe6', '#f1d8cf']]));
  const ST = [
    ['数据 batch', '过滤 / 配比', '→ 7.1'],
    ['前向', 'QK-norm', 'soft-capping'],
    ['logits', 'z-loss', '→ 3.1'],
    ['loss', 'warmup', '→ 2.3'],
    ['反向梯度', '混合精度 · EGS', '→ 1.3 · 式(3)'],
    ['optimizer', 'grad clip', '+ wd（→ 2.2）'],
    ['参数', 'MuonClip', 'QK-clip（→ 2.5）'],
  ];
  const CXS = [62, 158, 254, 350, 446, 542, 638];
  body.push(cap(36, 28, '稳定原语 placement：每个问题在它的原生截面处理，串扰最少（§6）', { size: 12, color: 'var(--ink-soft)' }));
  body.push(cap(36, 50, '一个训练 step 的数据流 →', { size: 9.5, color: 'var(--ink-faint)' }));

  ST.forEach(([t], i) => {
    body.push(gradCard(UID, 'station', CXS[i] - 44, 60, 88, 38, '#aebcd2', 7));
    body.push(`<text class="dia-title" x="${CXS[i]}" y="84" text-anchor="middle" font-size="10">${t}</text>`);
    if (i) { body.push(edge([CXS[i - 1] + 44, 79], [CXS[i] - 44, 79], { pulse: true, dur: 1.5, delay: i * 0.22, uid: UID, eid: `s${i}` })); body.push(arrowHead(CXS[i] - 44, 79, 1, 0)); }
  });
  ST.forEach(([, g1, g2], i) => {
    body.push(`<g class="sig-cell" style="--i:${(0.2 + i * 0.2).toFixed(2)}">`);
    body.push(gradCard(UID, 'guard', CXS[i] - 47, 128, 94, 46, '#cbb98d', 7));
    body.push(`<text class="dia-title" x="${CXS[i]}" y="148" text-anchor="middle" font-size="9.5">${g1}</text>`);
    body.push(`<text class="dia-sub" x="${CXS[i]}" y="164" text-anchor="middle" font-size="8.5">${g2}</text>`);
    body.push(`</g>`);
    body.push(`<path class="dia-edge dash" d="M${CXS[i]} 98 V 128"/>`);
  });

  body.push(cap(40, 210, '监控总线', { size: 10.5, weight: '650' }));
  body.push(`<line x1="40" y1="230" x2="690" y2="230" stroke="var(--seal)" stroke-width="1.3" class="sig-dashflow"/>`);
  const MET = [['grad norm', 170, 100], ['update ratio', 320, 112], ['logit max', 466, 96], ['attention entropy', 610, 140]];
  MET.forEach(([t, cx, w]) => {
    body.push(gradCard(UID, 'bus', cx - w / 2, 216, w, 28, '#cf9d92', 6));
    body.push(`<text class="dia-title dia-mono" x="${cx}" y="234" text-anchor="middle" font-size="9.5">${t}</text>`);
  });
  // 监控连线：从 grad clip 列（542）接到 grad norm 卡（170），与旁注「clip 返回值→total_norm」一致
  body.push(`<path class="dia-edge dash" d="M542 174 V 196 H 170 V 216"/>`);
  body.push(arrowHead(170, 216, 0, 1));
  body.push(cap(356, 188, 'clip 返回值顺带得到 total_norm', { size: 8.5, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(cap(40, 268, 'grad norm spike 先行于 collapse 数步、多由 embedding 层异常梯度引起（GLM-130B §3）—— 分位数定阈值 + 触发率监控', { size: 9.5 }));
  body.push(cap(40, 286, 'LR 端：warmup / schedule 改的是 LR 这个标量序列、不改数据流（→ 2.3），贯穿全程', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 300, body, { label: '一个训练 step 的七个截面各挂稳定原语，底部监控总线收集 grad norm 等四类信号，clip 返回值顺带得到 total_norm' }).svg();
}

/* ============================================================
 * 2.4 §2（afterHeading）— 方向保持：圆投影 vs 方盒投影
 * ============================================================ */
function directionGeometry() {
  const UID = 't2d2';
  const body = [];
  body.push(gradDefs(UID, [['good', '#ecf2ec', '#dfe9df'], ['bad', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 28, 'g=(100,1)、τ=1：范数裁剪投影到圆、方向不变；逐值裁剪投影到方盒、方向扭到 45°', { size: 12, color: 'var(--ink-soft)' }));

  // 左：范数裁剪（圆）
  body.push(gradCard(UID, 'good', 36, 52, 316, 200, '#a9bfa9'));
  body.push(cap(52, 74, '范数裁剪 = 投影到欧氏球', { size: 10.5, weight: '650' }));
  const ox = 90, oy = 210, R = 96;
  body.push(`<path d="M${ox + R} ${oy} A ${R} ${R} 0 0 0 ${ox} ${oy - R}" fill="none" stroke="#a9bfa9" stroke-width="1.4"/>`);
  body.push(`<line class="dia-edge" x1="${ox}" y1="${oy}" x2="${ox + 230}" y2="${oy}"/>`);
  body.push(`<line class="dia-edge" x1="${ox}" y1="${oy}" x2="${ox}" y2="${oy - 120}"/>`);
  const ang = Math.atan(1 / 100);
  // 原 g（淡，延长）
  body.push(`<line x1="${ox}" y1="${oy}" x2="${ox + 220 * Math.cos(ang)}" y2="${oy - 220 * Math.sin(ang)}" stroke="var(--ink-faint)" stroke-width="1.2" stroke-dasharray="4 3"/>`);
  // 裁剪后（沿同方向到圆）
  body.push(`<line x1="${ox}" y1="${oy}" x2="${ox + R * Math.cos(ang)}" y2="${oy - R * Math.sin(ang)}" stroke="var(--ink)" stroke-width="2.2"/>`);
  body.push(arrowHead(ox + R * Math.cos(ang), oy - R * Math.sin(ang), Math.cos(ang), -Math.sin(ang)));
  body.push(cap(ox + 150, oy - 6, '原 g=(100,1)', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(ox + R + 6, oy - 32, '裁剪后 ≈(1.0,0.01)', { mono: true, size: 9 }));
  body.push(cap(52, 234, '方向偏差精确为 0°，坐标间相对结构完整保留', { size: 9, color: 'var(--ink-soft)' }));

  // 右：逐值裁剪（方盒）
  body.push(gradCard(UID, 'bad', 368, 52, 316, 200, '#cf9d92'));
  body.push(cap(384, 74, '逐值裁剪 = 投影到方盒（逐坐标截断）', { size: 10.5, weight: '650', color: 'var(--seal-deep)' }));
  const bx = 420, by = 210, B = 96;
  body.push(`<rect x="${bx}" y="${by - B}" width="${B}" height="${B}" fill="none" stroke="#cf9d92" stroke-width="1.4"/>`);
  body.push(`<line class="dia-edge" x1="${bx}" y1="${by}" x2="${bx + 230}" y2="${by}"/>`);
  body.push(`<line class="dia-edge" x1="${bx}" y1="${by}" x2="${bx}" y2="${by - 120}"/>`);
  body.push(`<line x1="${bx}" y1="${by}" x2="${bx + 220 * Math.cos(ang)}" y2="${by - 220 * Math.sin(ang)}" stroke="var(--ink-faint)" stroke-width="1.2" stroke-dasharray="4 3"/>`);
  body.push(`<line x1="${bx}" y1="${by}" x2="${bx + B}" y2="${by - B}" stroke="var(--seal)" stroke-width="2.2"/>`);
  body.push(arrowHead(bx + B, by - B, 1, -1));
  body.push(`<path d="M${bx + 40} ${by} A 40 40 0 0 0 ${bx + 40 * Math.cos(Math.PI / 4)} ${by - 40 * Math.sin(Math.PI / 4)}" fill="none" stroke="var(--seal-deep)" stroke-width="1.2"/>`);
  body.push(cap(bx + 48, by - 18, '45°', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(bx + 120, by - 100, '裁剪后 (1,1)', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 234, '方向角从 0.57° 扭到 45°，偏差约 44.4°', { size: 9, color: 'var(--seal-deep)' }));

  body.push(sealNote(36, 272, 648, '高维下逐值裁剪把方向推向符号向量 sign(g)，相对幅度信息丢失；扭曲的梯度在 EMA 里驻留数十步，代价不是一步的事'));
  body.push(cap(36, 316, '向量方向为示意（坐标值见标签）；范数裁剪是「可信半径内尽量不动原梯度」的唯一解（式 2 欧氏投影）', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 330, body, { label: '范数裁剪投影到圆方向不变偏差 0，逐值裁剪投影到方盒方向扭到 45 度偏差 44.4 度，g=(100,1) τ=1' }).svg();
}

/* ============================================================
 * 2.4 §4（afterHeading）— clip × Adam：spike 宿醉窗口
 * ============================================================ */
function clipHangover() {
  const UID = 't2d3';
  const body = [];
  body.push(gradDefs(UID, [['danger', '#f8ebe6', '#f1d8cf'], ['panel', '#fbf7ef', '#f4ecdd']]));
  body.push(cap(36, 28, '一个 100× 的 spike 把 v 抬高 500 倍、√v̂ 抬高约 22 倍，随后以时间常数 20 步指数回落（「宿醉」）；clip 在源头截断', { size: 11.5, color: 'var(--ink-soft)' }));

  const OX = 70, OY = 240, XW = 430, YH = 168;
  const T0 = 10, TMAX = 90;
  const px = (t) => OX + (t / TMAX) * XW;
  const py = (r) => OY - (Math.min(r, 24) / 24) * YH;
  body.push(gradCard(UID, 'panel', 36, 48, 480, 210, '#cbb98d', 12));
  // 宿醉窗口 shading（spike 后 20 步）
  body.push(`<rect x="${px(T0)}" y="${OY - YH}" width="${px(T0 + 20) - px(T0)}" height="${YH}" fill="url(#${UID}-danger)" opacity="0.55"/>`);
  body.push(cap(px(T0 + 10), OY - 40, '宿醉窗口', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(px(T0 + 10), OY - 26, '≈20 步', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX + XW}" y2="${OY}"/>`);
  body.push(`<line class="dia-edge strong" x1="${OX}" y1="${OY}" x2="${OX}" y2="${OY - YH - 10}"/>`);
  body.push(arrowHead(OX + XW, OY, 1, 0));
  body.push(arrowHead(OX, OY - YH - 10, 0, -1));
  body.push(cap(OX + XW, OY + 18, 'step', { size: 9.5, anchor: 'end' }));
  body.push(cap(OX - 8, OY - YH - 4, '√v̂ 倍数', { size: 9, anchor: 'end' }));
  [1, 8, 16, 24].forEach((r) => {
    body.push(`<line x1="${OX}" y1="${py(r)}" x2="${OX + XW}" y2="${py(r)}" stroke="var(--rule)" stroke-width="0.7" stroke-dasharray="3 4"/>`);
    body.push(cap(OX - 8, py(r) + 4, String(r), { mono: true, size: 8.5, anchor: 'end' }));
  });
  // 不裁：spike 后 sqrt(1+499*exp(-dt/20))
  const noclip = [];
  for (let t = 0; t <= TMAX; t++) {
    const r = t < T0 ? 1 : Math.sqrt(1 + 499 * Math.exp(-(t - T0) / 20));
    noclip.push(`${px(t).toFixed(1)} ${py(r).toFixed(1)}`);
  }
  const dn = 'M' + noclip.join(' L');
  body.push(`<path d="${dn}" fill="none" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(pathPulse(dn, { dur: 3.6, delay: 0.3 }));
  // 裁：平直
  body.push(`<line x1="${OX}" y1="${py(1)}" x2="${OX + XW}" y2="${py(1)}" stroke="#a9bfa9" stroke-width="2"/>`);
  body.push(`<g filter="url(#${UID}-sh)"><circle cx="${px(T0)}" cy="${py(22.4)}" r="4" fill="var(--seal)"/></g>`);
  body.push(cap(px(T0) + 8, py(22.4) - 6, 'spike：√v̂ 跳 22×', { size: 9, color: 'var(--seal-deep)' }));

  body.push(`<line x1="540" y1="70" x2="572" y2="70" stroke="var(--seal)" stroke-width="2"/>`);
  body.push(cap(580, 74, '不裁', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<line x1="540" y1="92" x2="572" y2="92" stroke="#a9bfa9" stroke-width="2"/>`);
  body.push(cap(580, 96, '裁（clip）', { size: 9.5 }));
  body.push(cap(540, 126, 'v 跳 (1−β2)k^2', { mono: true, size: 9 }));
  body.push(cap(540, 142, '= 0.05×10^4 = 500×', { mono: true, size: 9 }));
  body.push(cap(540, 166, '时间常数 1/(1−β2)', { mono: true, size: 9 }));
  body.push(cap(540, 182, '= 20 步（β2=0.95）', { mono: true, size: 9 }));
  body.push(cap(540, 206, 'spike 方向在 m 里', { size: 9 }));
  body.push(cap(540, 222, '驻留约 10 步', { size: 9 }));

  body.push(sealNote(36, 278, 648, '罕见触发 = 保险丝（保护 v，两项代价都不发生）；每步都裁 = 归一化 regime，阈值与 LR 共同决定有效更新幅度，调参语义改变'));
  body.push(cap(36, 322, '常数缩放免疫：c_t 恒定时 m→c·m、v→c^2·v，比值 m̂/√v̂ 精确不变；变系数时被裁步信息确实丢了', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 336, body, { label: 'spike 宿醉：不裁一路 √v̂ 跳到 22 倍后按 20 步时间常数指数回落，裁一路平直，右侧 500 倍与时间常数算例' }).svg();
}

/* ============================================================
 * 2.5 §3（block 0）— Newton-Schulz 迭代与奇异值谱压缩
 * ============================================================ */
function newtonSchulz() {
  const UID = 't2e';
  const body = [];
  body.push(gradDefs(UID, [['data', '#f3f1ea', '#e7e3d8'], ['op', '#eef1f4', '#e2e7ec'], ['proj', '#ecf0f6', '#dfe6ef'], ['out', '#f8ebe6', '#f1d8cf'], ['warm', '#f7edde', '#f0e1c8']]));
  body.push(cap(36, 28, 'Newton-Schulz 正交化：只改奇异值、不动奇异向量 —— X_{k+1} = U·diag(f(σ_k))·V^T（式 8）', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 11.5) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + w / 2}" y="${y + (sub ? h / 2 - 3 : h / 2 + 4)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub" x="${x + w / 2}" y="${y + h / 2 + 15}" text-anchor="middle" font-size="8.5">${sub}</text>`);
  };
  card('data', 36, 62, 104, 48, '#c6c0af', 'G [n, m]', null, 12);
  card('op', 186, 62, 168, 48, '#aebcd2', 'X0 = G/‖G‖_F', '谱范数压进 [0, 1]', 11.5);
  body.push(zone({ x: 396, y: 36, w: 248, h: 176, label: '× T = 5 · bf16' }));
  card('data', 412, 66, 100, 40, '#c6c0af', 'X_k', '[m, n]', 12);
  card('op', 540, 60, 92, 44, '#aebcd2', 'A = X·X^T', '2m^2n', 10);
  card('op', 540, 126, 92, 44, '#aebcd2', 'B = bA + cA^2', '2m^3', 9.5);
  card('proj', 406, 136, 118, 44, '#aebcd2', 'X_{k+1}', 'aX + BX · 2m^2n', 10.5);
  body.push(edge([512, 86], [540, 82], { pulse: true, dur: 1.1, uid: UID, eid: 'l0' }));
  body.push(arrowHead(540, 82, 1, 0));
  body.push(edge([586, 104], [586, 126], { pulse: true, dur: 1.1, delay: 0.25, uid: UID, eid: 'l1' }));
  body.push(arrowHead(586, 126, 0, 1));
  body.push(edge([540, 148], [524, 158], { pulse: true, dur: 1.1, delay: 0.5, uid: UID, eid: 'l2' }));
  body.push(arrowHead(524, 158, -1, 0));
  body.push(edge([465, 136], [462, 106], { pulse: true, dur: 1.1, delay: 0.75, uid: UID, eid: 'l3' }));
  body.push(arrowHead(462, 106, 0, -1));
  body.push(edge([140, 86], [186, 86], { pulse: true, dur: 1.3, uid: UID, eid: 'in0' }));
  body.push(arrowHead(186, 86, 1, 0));
  body.push(edge([354, 86], [412, 86], { pulse: true, dur: 1.3, delay: 0.3, uid: UID, eid: 'in1' }));
  body.push(arrowHead(412, 86, 1, 0));
  card('out', 556, 232, 140, 44, '#cf9d92', 'O = X5 [n, m]', '≈ U S′ V^T（转置回原向）', 11);
  body.push(edge([465, 180], [556, 254], { pulse: true, dur: 1.4, delay: 1.2, uid: UID, eid: 'out' }));
  body.push(arrowHead(556, 254, 1, 0));

  // 奇异值谱
  const SY = 330;
  body.push(cap(56, 300, 'σ(X0)：归一化后散落 (0, 1]', { size: 9.5 }));
  body.push(cap(446, 300, 'σ(X5)：压进 [0.5, 1.5] 邻域（实测 [0.47, 1.20]）', { size: 9.5 }));
  body.push(`<line class="dia-edge" x1="66" y1="${SY}" x2="326" y2="${SY}"/>`);
  body.push(cap(66, SY + 16, '0', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(326, SY + 16, '1', { mono: true, size: 9, anchor: 'middle' }));
  [0.001, 0.01, 0.1, 0.5, 1.0].forEach((s, i) => {
    body.push(`<circle class="sig-cell" style="--i:${(0.2 + i * 0.2).toFixed(1)}" cx="${(66 + s * 260).toFixed(1)}" cy="${SY}" r="3.6" fill="var(--ink)"/>`);
  });
  body.push(cap(56, 366, 'f(σ) = aσ + bσ^3 + cσ^5，(a,b,c) = (3.4445, −4.7750, 2.0315)（式 9）', { mono: true, size: 9 }));
  body.push(cap(379, SY - 10, '5 步 f(σ)', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<path class="dia-edge" d="M330 ${SY} H 424"/>`);
  body.push(arrowHead(428, SY, 1, 0));
  body.push(`<rect x="${446 + 0.5 * 122}" y="${SY - 10}" width="122" height="20" rx="4" fill="var(--seal-wash)" stroke="var(--seal)" stroke-width="0.9" stroke-dasharray="3 3"/>`);
  body.push(`<line class="dia-edge" x1="446" y1="${SY}" x2="690" y2="${SY}"/>`);
  [0, 0.5, 1.0, 1.5, 2.0].forEach((s) => body.push(cap(446 + s * 122, SY + 16, String(s), { mono: true, size: 9, anchor: 'middle' })));
  [0.4705, 0.6989, 0.7121, 0.7654, 0.6964].forEach((s, i) => {
    body.push(`<circle class="sig-cell" style="--i:${(1.2 + i * 0.2).toFixed(1)}" cx="${(446 + s * 122).toFixed(1)}" cy="${SY}" r="3.6" fill="var(--seal)"/>`);
  });
  body.push(cap(36, 392, '开销 ≤ 6T·nm^2 FLOPs，对照该层前向+反向 6nmB：相对开销 ≤ T·m/B ≈ 0.7%（m=768）/ 0.5%（405B 档 m=16384）', { mono: true, size: 9 }));
  body.push(cap(36, 410, '谱轴为线性刻度（相近奇异值彼此重叠，精确值见正文数值表）；归一化用 Frobenius 范数（一次平方和可得），把谱范数压进收敛域是正确性前提', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 424, body, { label: 'Newton-Schulz 五步迭代回路，左下归一化后散落奇异值，右下压进 [0.47,1.20] 邻域，底部开销与归一化前提' }).svg();
}

/* ============================================================
 * 2.5 §2（afterHeading）— 谱约束最速下降：奇异值压平
 * ============================================================ */
function spectralFlatten() {
  const UID = 't2e2';
  const body = [];
  body.push(gradDefs(UID, [['before', '#f8ebe6', '#f1d8cf'], ['after', '#ecf2ec', '#dfe9df'], ['seal', '#c4503f', '#a83228'], ['card', '#eef1f4', '#e2e7ec']]));
  body.push(cap(36, 28, '谱约束下的最速下降 = msign(G) = UV^T：把更新的每个奇异值压平到 1，稀有方向被等权放大', { size: 12, color: 'var(--ink-soft)' }));

  // 左：奇异值谱 before → after
  body.push(gradCard(UID, 'before', 36, 56, 200, 170, '#cf9d92'));
  body.push(cap(52, 78, '正交化前 σ(G)', { size: 10, weight: '650', color: 'var(--seal-deep)' }));
  const before = [1.0, 0.55, 0.3, 0.14, 0.05];
  before.forEach((s, i) => {
    const x = 60 + i * 32, h = s * 110;
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.12).toFixed(2)}" x="${x}" y="${200 - h}" width="22" height="${h}" rx="3" fill="url(#${UID}-seal)"/>`);
  });
  body.push(cap(52, 216, '大奇异值主导，小方向近零（示意）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(edge([236, 140], [288, 140], { pulse: true, dur: 1.3, uid: UID, eid: 'f' }));
  body.push(arrowHead(288, 140, 1, 0));
  body.push(cap(262, 128, '压平', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  body.push(gradCard(UID, 'after', 288, 56, 200, 170, '#a9bfa9'));
  body.push(cap(304, 78, '正交化后 σ(UV^T)', { size: 10, weight: '650' }));
  for (let i = 0; i < 5; i++) {
    const x = 312 + i * 32, h = 110;
    body.push(`<rect class="sig-bar" style="--i:${(0.3 + i * 0.12).toFixed(2)}" x="${x}" y="${200 - h}" width="22" height="${h}" rx="3" fill="#a9bfa9"/>`);
  }
  body.push(cap(304, 216, '全部奇异值 = 1，等权对待', { size: 8.5, color: 'var(--ink-faint)' }));

  // 右：两种约束对照
  const constraintCard = (y, stroke, name, cons, dir, opt, hot) => {
    body.push(gradCard(UID, 'card', 506, y, 178, 78, stroke, 8));
    body.push(`<text class="dia-title" x="522" y="${y + 20}" font-size="12">${name}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="522" y="${y + 38}" font-size="9.5">${cons} → ${dir}</text>`);
    body.push(`<text class="dia-sub" x="522" y="${y + 58}" font-size="9" fill="${hot ? 'var(--seal-deep)' : 'var(--ink-soft)'}">${opt}</text>`);
  };
  constraintCard(56, '#aebcd2', 'Frobenius 约束', '‖Δ‖_F ≤ η', 'G/‖G‖_F', 'SGD：保留相对幅度', false);
  constraintCard(148, '#cf9d92', '谱约束', '‖Δ‖2 ≤ η', 'UV^T', 'Muon：压平到 1', true);

  body.push(sealNote(36, 248, 648, '每步最大下降量：Frobenius 约束 η‖G‖_F，谱约束 η‖G‖_*（核范数 = 奇异值之和）——谱 ↔ 核对偶范数配对'));
  body.push(cap(36, 292, 'Muon 博客实证：SGD-momentum 与 Adam 的更新矩阵条件数很高、被少数主方向垄断；正交化放大稀有方向（原文标注 speculation）', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 310, '旁证：Moonlight SVD 熵分析，1.2T token checkpoint 上超过 90% 权重矩阵在 Muon 下奇异值分布熵高于 AdamW', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 324, body, { label: '谱约束最速下降把奇异值从大小悬殊压平到全 1，右侧 Frobenius 约束对应 SGD、谱约束对应 Muon，下降量为核范数' }).svg();
}

/* ============================================================
 * 2.5 §4（afterHeading）— Moonlight 完整更新四段 + RMS 匹配
 * ============================================================ */
function moonlightPipeline() {
  const UID = 't2e3';
  const body = [];
  body.push(gradDefs(UID, [['s1', '#f7edde', '#f0e1c8'], ['s2', '#eef1f4', '#e2e7ec'], ['s3', '#ecf2ec', '#dfe9df'], ['s4', '#f8ebe6', '#f1d8cf']]));
  body.push(cap(36, 28, 'Muon 完整一步四段：momentum → NS5 正交化 → 尺度匹配 ×0.2·√max(A,B) → 解耦 weight decay', { size: 12, color: 'var(--ink-soft)' }));

  const stages = [
    ['s1', '#cbb98d', '① momentum', 'M_t = μM_{t−1} + G_t', 'μ=0.95 · Nesterov 喂 μM_t+G_t'],
    ['s2', '#aebcd2', '② NS5 正交化', 'O_t = NS5(μM_t + G_t)', '≈ U S′ V^T，S′∈[0.5,1.5]'],
    ['s3', '#a9bfa9', '③ 尺度匹配', '× 0.2·√max(A,B)', '抵消形状依赖 + 对齐 AdamW'],
    ['s4', '#cf9d92', '④ 解耦 wd', '+ λ·W_{t−1}', 'λ=0.1，不经过正交化项'],
  ];
  stages.forEach(([g, stroke, t, f, s], i) => {
    const x = 36 + i * 166;
    body.push(gradCard(UID, g, x, 56, 152, 78, stroke, 8));
    body.push(`<text class="dia-title" x="${x + 76}" y="78" text-anchor="middle" font-size="11.5">${t}</text>`);
    body.push(`<text class="dia-sub dia-mono" x="${x + 76}" y="98" text-anchor="middle" font-size="9">${f}</text>`);
    body.push(`<text class="dia-sub" x="${x + 76}" y="118" text-anchor="middle" font-size="8">${s}</text>`);
    if (i < 3) { body.push(edge([x + 152, 95], [x + 166, 95], { pulse: true, dur: 1.2, delay: i * 0.3, uid: UID, eid: `p${i}` })); body.push(arrowHead(x + 166, 95, 1, 0)); }
  });

  // RMS 匹配解释
  body.push(gradCard(UID, 's3', 36, 156, 648, 92, '#a9bfa9'));
  body.push(cap(52, 178, '为什么乘 0.2·√max(A,B)（引理 1 + 附录 A）', { size: 10.5, weight: '650' }));
  body.push(cap(52, 198, 'O=UV^T 的理论 RMS = √(1/max(A,B))：宽矩阵 [H,4H] 更新被多压 √4=2 倍，GQA/MLA 小 KV head 更新又过大', { size: 9.5 }));
  body.push(cap(52, 216, '×√max(A,B) 抵消形状依赖 → RMS 回到与形状无关的常数；×0.2 对齐 AdamW 经验 RMS（0.2–0.4 区间，扫描取 0.2）', { size: 9.5 }));
  body.push(cap(52, 236, '回报：RMS 匹配后直接复用 AdamW 网格搜索出的 lr 与 wd，不再单独调参（不是「超参无关紧要」）', { size: 9.5, color: 'var(--ink-soft)' }));

  body.push(sealNote(36, 268, 648, 'wd 的由来：Moonlight 放大规模后权重与层输出 RMS 持续增长、超出 bf16 高精度区间，加解耦 wd 把过训练区段 loss 压低'));
  body.push(cap(36, 312, '最终式 (12)：W_t = W_{t−1} − η_t(0.2·O_t·√max(A,B) + λW_{t−1})；对 RMSNorm gamma 施加 wd 防层输出 RMS 失控', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 326, body, { label: 'Muon 四段流水线 momentum→NS5→×0.2√max→+λW，下方 RMS 匹配引理 1 解释形状依赖与对齐 AdamW，底部 wd 由来' }).svg();
}

/* ============================================================
 * 2.5 §5（block 1）— 参数二分：Muon vs AdamW
 * ============================================================ */
function paramSplit() {
  const UID = 't2e4';
  const body = [];
  body.push(gradDefs(UID, [['root', '#f3f1ea', '#e7e3d8'], ['muon', '#f7edde', '#f0e1c8'], ['adam', '#eef1f4', '#e2e7ec']]));
  body.push(cap(36, 28, '参数二分：隐藏层矩阵走 Muon，其余（查表/读出/标量）走 AdamW —— 谱框架只对算子型参数有定义', { size: 12, color: 'var(--ink-soft)' }));

  body.push(gradCard(UID, 'root', 280, 52, 160, 40, '#c6c0af', 8));
  body.push(`<text class="dia-title" x="360" y="77" text-anchor="middle" font-size="12">参数全集</text>`);
  body.push(`<path class="dia-edge strong" d="M360 92 V 108 H 180 V 124"/>`);
  body.push(`<path class="dia-edge strong" d="M360 92 V 108 H 540 V 124"/>`);
  body.push(arrowHead(180, 124, 0, 1));
  body.push(arrowHead(540, 124, 0, 1));
  body.push(easePulse('M360 92 V 108 H 180 V 124', 0.2, 1.6));
  body.push(easePulse('M360 92 V 108 H 540 V 124', 0.5, 1.6));

  body.push(gradCard(UID, 'muon', 36, 124, 300, 130, '#cbb98d'));
  body.push(cap(52, 146, '隐藏层矩阵 → Muon', { size: 11, weight: '650' }));
  body.push(cap(52, 166, 'attention Q/K/V/O（按 head 分块）', { size: 9 }));
  body.push(cap(52, 182, 'FFN 三矩阵、MoE expert', { size: 9 }));
  body.push(cap(52, 204, 'M_t → NS5 → ×0.2√max(A,B) → +λW', { mono: true, size: 9 }));
  body.push(cap(52, 226, '优化器态：1 份 momentum buffer', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(52, 242, 'Q/K/V 各自单独过 Muon 优于拼成 QKV', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(gradCard(UID, 'adam', 384, 124, 300, 130, '#aebcd2'));
  body.push(cap(400, 146, '其余 → AdamW', { size: 11, weight: '650' }));
  body.push(cap(400, 166, 'embedding、lm_head（虽是 2D 也排除）', { size: 9 }));
  body.push(cap(400, 182, 'RMSNorm gain、bias、scalar、router', { size: 9 }));
  body.push(cap(400, 204, 'm̂/√v̂ 逐坐标自适应 + 解耦 wd', { mono: true, size: 9 }));
  body.push(cap(400, 226, '优化器态：m、v 两份', { size: 9, color: 'var(--ink-soft)' }));
  body.push(cap(400, 242, 'betas (0.9,0.95)、ε=10^-^8', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 274, 648, 'embedding 反向是 scatter-add、天然行稀疏，正交化会把稀疏结构摊成稠密等幅更新，与查表语义相斥；lm_head 同理'));
  body.push(cap(36, 318, '矩阵参数走 Muon 后优化器态从每参数 2 份降到 1 份（内存需求与 SGD-momentum 相同）—— models 1.2 式 (8) 里实打实的削减', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 332, body, { label: '参数二分树：隐藏层矩阵走 Muon 一份 momentum，其余 embedding/lm_head/norm/scalar 走 AdamW 两份矩，底部行稀疏解释' }).svg();
}

/* ============================================================
 * 2.5 §7（afterHeading）— MuonClip：per-head 权重端控制回路
 * ============================================================ */
function muonClip() {
  const UID = 't2e5';
  const body = [];
  body.push(gradDefs(UID, [['mon', '#eef1f4', '#e2e7ec'], ['dec', '#f7edde', '#f0e1c8'], ['act', '#f8ebe6', '#f1d8cf'], ['ok', '#ecf2ec', '#dfe9df']]));
  body.push(cap(36, 28, 'MuonClip 把干预点从 logit 移到权重：post-update 的 per-head QK-Clip，是一个控制回路而非病因治疗', { size: 12, color: 'var(--ink-soft)' }));

  const card = (g, x, y, w, h, stroke, title, sub, tsize = 11) => {
    body.push(gradCard(UID, g, x, y, w, h, stroke, 8));
    body.push(`<text class="dia-title" x="${x + w / 2}" y="${y + (sub ? h / 2 - 4 : h / 2 + 4)}" text-anchor="middle" font-size="${tsize}">${title}</text>`);
    if (sub) body.push(`<text class="dia-sub dia-mono" x="${x + w / 2}" y="${y + h / 2 + 14}" text-anchor="middle" font-size="8.5">${sub}</text>`);
  };
  card('mon', 36, 60, 180, 64, '#aebcd2', '前向：监控 max logit', 'S_max^h = (1/√d)·max Q_i·K_j^T', 11);
  card('dec', 256, 60, 160, 64, '#cbb98d', 'S_max^h > τ ?', 'τ=100，逐 head 判断', 11.5);
  card('act', 456, 60, 228, 64, '#cf9d92', '权重等比收缩', 'W_q←γ^α·W_q，W_k←γ^(1−α)·W_k', 11);
  body.push(edge([216, 92], [256, 92], { pulse: true, dur: 1.2, uid: UID, eid: 'a' }));
  body.push(arrowHead(256, 92, 1, 0));
  body.push(edge([416, 92], [456, 92], { pulse: true, dur: 1.2, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(456, 92, 1, 0));
  body.push(cap(436, 84, '是', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // γ 徽章
  body.push(gradCard(UID, 'ok', 200, 146, 320, 44, '#a9bfa9', 8));
  body.push(`<text class="dia-title dia-mono" x="360" y="166" text-anchor="middle" font-size="11">γ_h = min(1, τ/S_max^h)，α=0.5 均摊</text>`);
  body.push(`<text class="dia-sub" x="360" y="182" text-anchor="middle" font-size="9">两侧各缩 γ^α 与 γ^(1−α) → logit 整体缩 γ_h</text>`);

  // post-update 反馈回路（绕过徽章下方）
  const fb = 'M570 124 V 206 H 126 V 124';
  body.push(`<path class="dia-edge dash" d="${fb}"/>`);
  body.push(easePulse(fb, 0.8, 2.2));
  body.push(arrowHead(126, 124, 0, -1));
  body.push(cap(360, 222, 'post-update：optimizer 之后、下一步前向之前 —— 不进计算图、不改梯度统计（m/v/momentum 不受影响）', { size: 9, anchor: 'middle', color: 'var(--ink-faint)' }));

  body.push(sealNote(36, 240, 648, 'K2：τ=100、WSD schedule、15.5T token 零 loss spike；max logit 初期封顶 100，约 30% 训练步后自行回落、τ 全程无需调整'));
  body.push(cap(36, 284, '与 soft-cap 分工：soft-cap 改前向非线性、每步生效；QK-clip 只在超阈时生效、作用在权重漂移的慢时间尺度', { size: 9.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 302, 'MLA 下 QK-Norm 不适用（Key 不完整物化），只有 QK-clip 可用；它压制表型，「为何 Muon 下 logit 更易漂移」尚无定论', { size: 9.5, color: 'var(--ink-faint)' }));
  return scene(720, 316, body, { label: 'MuonClip 控制回路：前向监控 max logit，超 τ=100 时逐 head 等比收缩 QK 权重，γ=min(1,τ/S)，post-update 反馈不进计算图，K2 零 spike' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  // 2.1 SGD 与 momentum
  { dim: 'training', slug: '02-optimizers/01-sgd-and-momentum', replacesBlock: 0, title: 'momentum 两种写法：速度形式 × EMA 形式', svg: momentumTwoForms },
  { dim: 'training', slug: '02-optimizers/01-sgd-and-momentum', afterHeading: /^## 2\. /, title: '最优步长 η*(B)：小 batch 正比、大 batch 饱和', svg: optimalStep },
  { dim: 'training', slug: '02-optimizers/01-sgd-and-momentum', afterHeading: /^## 4\. /, title: 'Nesterov：先外推再求梯，冲过头提前刹车', svg: nesterovLookahead },
  { dim: 'training', slug: '02-optimizers/01-sgd-and-momentum', replacesBlock: 1, title: '二次碗：GD zigzag vs heavy ball —— κ 开方', svg: quadraticBowl },
  { dim: 'training', slug: '02-optimizers/01-sgd-and-momentum', afterHeading: /^## 6\. /, title: 'momentum × 噪声：累积放大 vs 注入压低', svg: noiseTwoFaces },
  // 2.2 Adam → AdamW
  { dim: 'training', slug: '02-optimizers/02-adam-and-adamw', replacesBlock: 0, title: 'Adam 双通道汇合；L2 与 AdamW 的 λθ 支路', svg: adamChannels },
  { dim: 'training', slug: '02-optimizers/02-adam-and-adamw', afterHeading: /^## 3\. /, title: 'bias correction：权重和 1−β^t 与两个时标', svg: biasCorrection },
  { dim: 'training', slug: '02-optimizers/02-adam-and-adamw', afterHeading: /^## 5\. /, title: 'Reddi 反例：Adam 走向最坏点，AMSGrad 回归', svg: reddiCycle },
  { dim: 'training', slug: '02-optimizers/02-adam-and-adamw', afterHeading: /^## 6\. /, title: 'L2 vs AdamW：相对衰减率的 1000 倍落差', svg: decayDisparity },
  // 2.3 LR schedule
  { dim: 'training', slug: '02-optimizers/03-lr-schedules', replacesBlock: 0, title: 'WSD vs cosine：stable 段把预算决策推迟', svg: lrSchedules },
  { dim: 'training', slug: '02-optimizers/03-lr-schedules', afterHeading: /^## 2\. /, title: 'RAdam：早期 v̂ 方差与修正因子 r_t', svg: radamWarmup },
  { dim: 'training', slug: '02-optimizers/03-lr-schedules', afterHeading: /^## 5\. /, title: 'critical batch：步数-样本权衡双曲线', svg: criticalBatch },
  // 2.4 梯度裁剪与稳定性
  { dim: 'training', slug: '02-optimizers/04-gradient-clipping-and-stability', replacesBlock: 0, title: '稳定原语 placement：七站截面 + 监控总线', svg: stabilityPlacement },
  { dim: 'training', slug: '02-optimizers/04-gradient-clipping-and-stability', afterHeading: /^## 2\. /, title: '方向保持：圆投影 vs 方盒投影（44.4°）', svg: directionGeometry },
  { dim: 'training', slug: '02-optimizers/04-gradient-clipping-and-stability', afterHeading: /^## 4\. /, title: 'clip × Adam：spike 宿醉窗口约 20 步', svg: clipHangover },
  // 2.5 Muon 与谱方法
  { dim: 'training', slug: '02-optimizers/05-muon-and-spectral', replacesBlock: 0, title: 'Newton-Schulz：5 步把奇异值压进 [0.5, 1.5]', svg: newtonSchulz },
  { dim: 'training', slug: '02-optimizers/05-muon-and-spectral', afterHeading: /^## 2\. /, title: '谱约束最速下降：奇异值压平到 1', svg: spectralFlatten },
  { dim: 'training', slug: '02-optimizers/05-muon-and-spectral', afterHeading: /^## 4\. /, title: 'Moonlight 四段更新 + RMS 匹配', svg: moonlightPipeline },
  { dim: 'training', slug: '02-optimizers/05-muon-and-spectral', replacesBlock: 1, title: '参数二分：隐藏矩阵 Muon、其余 AdamW', svg: paramSplit },
  { dim: 'training', slug: '02-optimizers/05-muon-and-spectral', afterHeading: /^## 7\. /, title: 'MuonClip：per-head 权重端控制回路', svg: muonClip },
];