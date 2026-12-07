// cluster P7（07-colocation）场景图：替换各章无语言围栏 ASCII 块 + 签名插入
// 规范见 STYLE.md；组件库见 figure-kit.mjs；视觉语言基准 gpu-p02.mjs（渐变卡 + 软阴影 + 左名右值双栏 + 朱砂 callout）。
// 脉冲渐变：用页面级 PULSE_GRAD_DEFS 的固定 id（Chapter.astro 注入），不自建 per-scene defs。
// 所有 pulse delay < 3.5s（fig-check 截图时刻语义完整）；sig-bar --i ≤ 2.6；sig-cell --i ≤ 2.6。
// 图内文字讲人话：标签用日常描述（「在线此刻没用的核」「先缩离线可用核」），数字保留。
// census（无语言围栏 0 计）：7.1 block0 昼夜摆动曲线；7.2 block0 干扰五通道 / block1 CAT-MBA 耦合 / block2 检测-抑制闭环。
//   7.3 昼夜潮汐在 ```text 带语言围栏 → 管线逐字保留代码面板，矢量图走 afterHeading。
// 注册：7.1 §2(block0)/§3/§4/§5/§6/§7；7.2 §2(block0)/§3/§4(block1)/§5/§6/§7/§8(block2)；
//       7.3 §2/§3/§4/§5/§6/§7/§8（afterHeading 均精确命中一行）。

import { scene, node, edge, zone, cap as kitCap, bars, timeline, PULSE_GRAD_ID } from '../figure-kit.mjs';

// CSS .dia-cap 的 fill 会覆盖 cap() 的 fill 属性——显式传 color 时补 inline style 提权。
const cap = (x, y, t, o = {}) => {
  const s = kitCap(x, y, t, o);
  return o.color ? s.replace(`fill="${o.color}"`, `style="fill:${o.color}" fill="${o.color}"`) : s;
};

// 渐变 defs + 软阴影（沿 gpu-p02 视觉语言）
const gradDefs = (UID, grads, horizontal = false) => {
  const [x2, y2] = horizontal ? [1, 0] : [0, 1];
  const g = grads.map(([id, a, b]) => `<linearGradient id="${UID}-${id}" x1="0" y1="0" x2="${x2}" y2="${y2}"><stop offset="0" stop-color="${a}"/><stop offset="1" stop-color="${b}"/></linearGradient>`).join('');
  return `<defs>${g}<filter id="${UID}-sh" x="-20%" y="-20%" width="140%" height="140%"><feDropShadow dx="0" dy="1.5" stdDeviation="2.2" flood-color="#181b20" flood-opacity="0.10"/></filter></defs>`;
};
const gradCard = (UID, g, x, y, w, h, stroke, rx = 10) =>
  `<g filter="url(#${UID}-sh)"><rect x="${x}" y="${y}" width="${w}" height="${h}" rx="${rx}" fill="url(#${UID}-${g})" stroke="${stroke}" stroke-width="1.1"/></g>`;

// 暖→冷 ramp（与试点同色系）
const RAMP = {
  hot: ['hot', '#f8ebe6', '#f1d8cf', '#cf9d92'],
  warm: ['warm', '#f7edde', '#f0e1c8', '#cbb98d'],
  sand: ['sand', '#f4f0e3', '#ece4d0', '#c6c0af'],
  cool: ['cool', '#eef1f4', '#e2e7ec', '#aebcd2'],
  cold: ['cold', '#e9edf2', '#d9e1ea', '#9fb0c6'],
  ok: ['ok', '#ecf2ec', '#dfe9df', '#a9bfa9'],
  seal: ['seal', '#c4503f', '#a83228', '#a83228'],
  panel: ['panel', '#fbf7ef', '#f4ecdd', '#cbb98d'],
};
const rampDefs = (UID, keys) => gradDefs(UID, keys.map((k) => [RAMP[k][0], RAMP[k][1], RAMP[k][2]]));
const rampCard = (UID, k, x, y, w, h, rx = 10) => gradCard(UID, RAMP[k][0], x, y, w, h, RAMP[k][3], rx);

// 缓动脉冲（spline 配速：端点慢中段快）；reduced-motion 由 CSS 隐藏 dia-pulse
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

// Catmull-Rom → 三次贝塞尔平滑曲线
const smoothPath = (pts) => {
  if (pts.length < 2) return '';
  let d = `M${pts[0][0].toFixed(1)} ${pts[0][1].toFixed(1)}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    const c1x = p1[0] + (p2[0] - p0[0]) / 6, c1y = p1[1] + (p2[1] - p0[1]) / 6;
    const c2x = p2[0] - (p3[0] - p1[0]) / 6, c2y = p2[1] - (p3[1] - p1[1]) / 6;
    d += ` C${c1x.toFixed(1)} ${c1y.toFixed(1)}, ${c2x.toFixed(1)} ${c2y.toFixed(1)}, ${p2[0].toFixed(1)} ${p2[1].toFixed(1)}`;
  }
  return d;
};

// 设计化 callout：朱砂水洗底 + 一到两行人话（取代密集 monospace dump）
const callout = (x, y, w, lines, { h = 26, size = 9.8, tone = 'seal' } = {}) => {
  const fill = tone === 'seal' ? 'var(--seal-wash)' : 'var(--paper-sunk)';
  const stroke = tone === 'seal' ? 'var(--seal)' : 'var(--rule)';
  const color = tone === 'seal' ? 'var(--seal-deep)' : 'var(--ink-soft)';
  const out = [`<rect x="${x}" y="${y}" width="${w}" height="${h}" rx="6" fill="${fill}" stroke="${stroke}" stroke-opacity="0.35"/>`];
  lines.forEach((t, i) => out.push(cap(x + 12, y + 17 + i * 16, t, { size, color })));
  return out.join('');
};

// 左名 / 右值双栏卡（扫读主结构）
const dualCard = (UID, k, x, y, w, h, name, sub, right, rightSub, { nameSize = 12.5, rightSize = 11, hot = false } = {}) => {
  const out = [rampCard(UID, k, x, y, w, h)];
  out.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="${nameSize}">${name}</text>`);
  if (sub) out.push(`<text class="dia-sub" x="${x + 16}" y="${y + 40}" font-size="9">${sub}</text>`);
  if (right) out.push(cap(x + w - 16, y + 22, right, { size: rightSize, anchor: 'end', color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)', weight: '650', mono: true }));
  if (rightSub) out.push(cap(x + w - 16, y + 40, rightSub, { size: 9, anchor: 'end' }));
  return out.join('');
};

// 生长条（sig-bar）+ 左标签 + 右数值
const growBar = (x, y, w, h, fill, i, { label, value, labelW = 0, valueColor } = {}) => {
  const out = [];
  if (label) out.push(cap(x - 8, y + h / 2 + 3.5, label, { size: 9, anchor: 'end', mono: true }));
  out.push(`<rect class="sig-bar" style="--i:${i}" x="${x}" y="${y}" width="${w}" height="${h}" rx="3" fill="${fill}"/>`);
  if (value) out.push(cap(x + w + 8, y + h / 2 + 3.5, value, { size: 9.5, mono: true, color: valueColor ?? 'var(--ink-soft)', weight: '650' }));
  return out.join('');
};

/* ============================================================
 * 7.1 §2（block 0）— 在线昼夜摆动 + 离线填谷
 * ============================================================ */
function diurnalFill() {
  const UID = 'c7a';
  const body = [];
  body.push(rampDefs(UID, ['panel', 'warm', 'seal', 'cool']));
  body.push(`<defs><linearGradient id="${UID}-fill" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f1d8cf"/><stop offset="1" stop-color="#f8ebe6"/></linearGradient></defs>`);

  body.push(cap(36, 28, '在线推理白天忙、深夜闲；离线训练把深夜的空闲填起来 —— 收益来自两者的忙时错开', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(rampCard(UID, 'panel', 36, 44, 648, 244));

  // 坐标：t 0..24 → x70..670（25 px/h）；u 0..1 → y252..62（190 px）
  const X = (t) => 70 + 25 * t, Y = (u) => 252 - 190 * u;
  const online = [[0, 0.18], [4, 0.15], [6, 0.2], [8, 0.5], [10, 0.85], [12, 0.95], [14, 1.0], [16, 0.9], [18, 0.6], [20, 0.25], [22, 0.18], [24, 0.18]].map(([t, u]) => [X(t), Y(u)]);
  const total = [[0, 0.6], [4, 0.6], [6, 0.6], [8, 0.75], [10, 0.95], [12, 1.0], [14, 1.0], [16, 0.95], [18, 0.8], [20, 0.6], [22, 0.6], [24, 0.6]].map(([t, u]) => [X(t), Y(u)]);
  [[1.0, '1.0'], [0.6, '0.6'], [0.2, '0.2'], [0.0, '0.0']].forEach(([u, lab]) => {
    body.push(`<line class="dia-edge" x1="70" y1="${Y(u)}" x2="670" y2="${Y(u)}" stroke-dasharray="2 4"/>`);
    body.push(cap(64, Y(u) + 3, lab, { mono: true, size: 8, anchor: 'end' }));
  });
  body.push(`<line class="dia-edge strong" x1="70" y1="252" x2="670" y2="252"/>`);
  body.push(`<line class="dia-edge strong" x1="70" y1="252" x2="70" y2="62"/>`);
  [[0, '0h'], [6, '6h'], [12, '12h'], [18, '18h'], [24, '24h']].forEach(([t, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(t)}" y1="247" x2="${X(t)}" y2="257"/>`);
    body.push(cap(X(t), 270, lab, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(78, 56, '利用率', { size: 8.5 }));

  // 离线填谷阴影（合计曲线与在线曲线之间）
  const fillD = `M${total.map((p) => p.join(' ')).join(' L')} L${online.slice().reverse().map((p) => p.join(' ')).join(' L')} Z`;
  body.push(`<path d="${fillD}" fill="url(#${UID}-fill)" opacity="0.85"/>`);
  const dOn = smoothPath(online), dTot = smoothPath(total);
  body.push(`<path class="dia-edge strong" d="${dOn}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(`<path class="dia-edge strong" d="${dTot}" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(easePulse(dOn, 0, 2.6));
  body.push(easePulse(dTot, 0.5, 2.6));
  body.push(cap(430, 58, '白天在线高峰 ≈1.0', { size: 9, anchor: 'middle' }));
  body.push(cap(150, 196, '深夜在线不到 0.2', { size: 9, anchor: 'middle' }));
  body.push(cap(150, 214, '离线把谷填到 0.6 以上', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(596, 214, '离线填谷', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 图例
  body.push(`<line class="dia-edge strong" x1="36" y1="304" x2="58" y2="304" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(cap(64, 307, '在线 LS（昼夜摆动）', { size: 9 }));
  body.push(`<line class="dia-edge strong" x1="220" y1="304" x2="242" y2="304" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(cap(248, 307, '混部合计（离线 BE 填谷）', { size: 9 }));
  body.push(cap(430, 307, '阴影 = 离线占用的那部分（教学示意，非实测曲线）', { size: 9, color: 'var(--ink-faint)' }));

  // 分池 vs 混部 两张对照卡
  body.push(dualCard(UID, 'cool', 36, 320, 316, 56, '分池部署', '在线池深夜空转，离线池白天排队', '深夜 <0.2', '两批机器互相等'));
  body.push(dualCard(UID, 'warm', 368, 320, 316, 56, '单机混部', '离线只吃在线用剩的核，在线优先', '填到 0.6+', '同一批机器两班倒', { hot: true }));

  body.push(callout(36, 392, 648, ['离线吃的是在线的闲置，不是在线的份额：两个都满载的在线服务叠在一起只会互相拖慢（干扰隔离见 7.2）'], { h: 26 }));
  body.push(cap(36, 436, '一手数字：ByteDance 23%→60%、Alibaba 10%→45%（企业披露，各自测什么见 §7）；GPU 更闲 —— ASI 在线推理 SM 中位 6%', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 452, body, { label: '在线推理负载昼夜摆动与离线训练填空：白天在线高峰接近 1，深夜不到 0.2，混部后离线把谷填到 0.6 以上，阴影区是离线占用；分池部署在线池深夜空转，单机混部同一批机器两班倒；离线吃的是在线闲置不是在线份额' }).svg();
}

/* ============================================================
 * 7.1 §3（afterHeading）— QoS 五类 + 扩展资源 + webhook 转换
 * ============================================================ */
function qosFiveClasses() {
  const UID = 'c7b';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['hot', 'warm', 'sand', 'cool', 'cold', 'ok', 'panel']));

  body.push(cap(36, 28, 'Koordinator 给 Pod 分五等待遇：在线拿预留份额，离线只拿在线用剩的资源', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：QoS 五类（资源确定性 高→低，暖→冷）
  body.push(cap(36, 56, 'QoS 五类（待遇从高到低）', { size: 10, weight: '650' }));
  const qos = [
    ['SYSTEM', 'hot', '系统进程：延迟要保，但用量封顶', '无 K8S 映射', 'DaemonSet 等系统服务'],
    ['LSE', 'warm', '独占预留：独立资源池，极少用', 'Guaranteed', '中间件类'],
    ['LSR', 'sand', '预留绑核：要确定性', 'Guaranteed', '延迟极敏感在线'],
    ['LS', 'cool', '共享弹性：抗突发', 'Guaranteed/Burstable', '微服务 / 在线推理'],
    ['BE', 'cold', '尽力而为：极端情况可被杀', 'BestEffort', '离线批处理 / 训练'],
  ];
  qos.forEach(([name, k, sem, map, wl], i) => {
    const y = 66 + i * 44;
    body.push(rampCard(UID, k, 36, y, 336, 38, 8));
    body.push(`<text class="dia-title dia-mono" x="52" y="${y + 16}" font-size="10.5">${name}</text>`);
    body.push(cap(52, y + 31, sem, { size: 8.5 }));
    body.push(cap(356, y + 16, map, { mono: true, size: 8.5, anchor: 'end', color: 'var(--ink-soft)' }));
    body.push(cap(356, y + 31, wl, { size: 8, anchor: 'end' }));
  });
  body.push(cap(36, 300, '在线标 LS、离线标 BE；把离线标成 LSR 不会更快，只会挤占在线的预留池', { size: 9, color: 'var(--seal-deep)' }));

  // 右：扩展资源（短期 / 长期）+ webhook 转换
  body.push(cap(388, 56, '用剩的资源记成独立扩展资源（不放大 allocatable）', { size: 10, weight: '650' }));
  const batch = node({ id: 'batch', x: 388, y: 66, w: 142, h: 52, role: 'cache', title: 'batch-cpu/memory', sub: '在线此刻没用 · 随时收回', titleSize: 9.5, subSize: 7.5 });
  const mid = node({ id: 'mid', x: 542, y: 66, w: 142, h: 52, role: 'norm', title: 'mid-cpu/memory', sub: '预测长期不用 · 更稳', titleSize: 9.5, subSize: 7.5 });
  nodes.push(batch, mid); body.push(batch.svg, mid.svg);
  body.push(cap(388, 134, '单位 milli-core / bytes；旧 koordinator.sh 前缀已弃用', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(388, 150, '短命离线 Pod 吃 batch，较长命的吃 mid（§4.2）', { size: 8.5 }));

  const be = node({ id: 'be', x: 388, y: 168, w: 142, h: 46, role: 'attn', title: '离线 Pod request', sub: 'cpu 1 core', titleSize: 9.5, subSize: 7.5 });
  const wh = node({ id: 'wh', x: 542, y: 168, w: 142, h: 46, role: 'proj', title: 'ColocationProfile', sub: 'webhook 自动改写', titleSize: 9.5, subSize: 7.5 });
  nodes.push(be, wh); body.push(be.svg, wh.svg);
  body.push(edge(be, wh, { nodes, portFrom: be.right, portTo: wh.left, pulse: true, dur: 1.1, delay: 0.3, uid: UID, eid: 'w' }));
  body.push(arrowHead(wh.left[0], wh.left[1], 1, 0));
  body.push(cap(388, 232, '改写成 batch-cpu "1000" milli，并注入 qosClass /', { size: 8.5 }));
  body.push(cap(388, 246, 'priorityClassName / schedulerName（CRD 见正文 yaml）', { size: 8.5 }));
  body.push(cap(388, 268, '节点侧兑现：Group Identity（在线 2 / 离线 −1）、', { size: 8.5 }));
  body.push(cap(388, 282, 'RDT resctrl（离线默认限 30% way）、PSI·CPI 检测', { size: 8.5 }));
  body.push(cap(388, 300, '细节与计算见 7.2', { size: 8.5, color: 'var(--seal-deep)' }));

  // Priority 四档
  body.push(cap(36, 330, 'Priority 管排队位置，QoS 管运行时待遇 —— 两个维度，不是所有组合都合法：', { size: 9.5 }));
  [['koord-prod', '[9000,9999]', 'cool', 36], ['koord-mid', '[7000,7999]', 'sand', 198], ['koord-batch', '[5000,5999]', 'warm', 360], ['koord-free', '[3000,3999]', 'hot', 522]].forEach(([t, r, k, x], i) => {
    body.push(rampCard(UID, k, x, 340, 150, 34, 8));
    body.push(`<text class="dia-title dia-mono" x="${x + 75}" y="354" text-anchor="middle" font-size="9.5">${t}</text>`);
    body.push(cap(x + 75, 368, r, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(callout(36, 390, 648, ['不替换 kube-scheduler：scheduler-framework 挂插件 + 节点侧 Koordlet（DaemonSet）做隔离，RuntimeProxy 按 priority 设 cgroup'], { h: 26 }));
  body.push(cap(36, 434, '控制面三组件：Koord-Scheduler（调度/超卖/CPU 编排/SLO）、Koord-Descheduler（重调度）、Koord-Manager（webhook/超卖模型/水位）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 450, body, { label: 'Koordinator QoS 五类 SYSTEM LSE LSR LS BE 待遇从高到低，K8S 映射 Guaranteed Burstable BestEffort；用剩的资源记成独立扩展资源 batch-cpu 短期随时收回与 mid-cpu 长期预测，ColocationProfile webhook 把离线 Pod 的 1 core 改写成 batch-cpu 1000 milli；Priority 四档 prod mid batch free 管排队位置，与 QoS 是两个维度' }).svg();
}

/* ============================================================
 * 7.1 §4（afterHeading）— 闲置怎么变成离线可用的核 + 守恒
 * ============================================================ */
function reclaimFlow() {
  const UID = 'c7c';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['warm', 'sand', 'cool', 'cold', 'ok', 'hot', 'seal', 'panel']));

  body.push(cap(36, 28, '在线订了 80 核只用 20 核：剩下的 60 核打八折，48 核交给离线 —— 承诺可以超卖，物理用量不越界', { size: 12, color: 'var(--ink-soft)' }));

  // 96 核条（unit 6.75 px/核）：实占 20 / 闲置 60 / 未分配 16
  body.push(cap(36, 54, '算例节点 96 核（教学取值）：', { size: 9.5 }));
  body.push(`<rect x="36" y="64" width="135" height="24" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect x="171" y="64" width="405" height="24" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
  body.push(`<rect class="dia-mx-off" x="576" y="64" width="108" height="24" rx="3"/>`);
  body.push(cap(103, 80, '实占 20', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(373, 80, '在线此刻没用：60 核', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(630, 80, '未分配 16', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(36, 106, 'request 是预留、usage 是实占，两者之差才是可以让出去的闲置', { size: 9, color: 'var(--ink-faint)' }));

  // 计算链：闲置 → 安全折扣 → batch-cpu → 离线
  const idle = node({ id: 'idle', x: 36, y: 120, w: 150, h: 50, role: 'data', title: '闲置 60 核', sub: '(1−u_CPU)·C_cap = 0.75×80', titleSize: 10.5, subSize: 7.5 });
  const safe = node({ id: 'safe', x: 222, y: 120, w: 150, h: 50, role: 'op', title: '× 安全系数 0.8', sub: '留余量吸收用量抖动', titleSize: 10.5, subSize: 7.5 });
  const batch = node({ id: 'batch', x: 408, y: 120, w: 180, h: 50, role: 'attn', title: '可超卖 48 核', sub: 'batch-cpu: 48000 milli', titleSize: 10.5, subSize: 7.5 });
  const be = node({ id: 'be', x: 600, y: 125, w: 84, h: 40, role: 'cache', title: '离线 BE', sub: '可抢占续跑', titleSize: 9, subSize: 6.8 });
  nodes.push(idle, safe, batch, be); body.push(idle.svg, safe.svg, batch.svg, be.svg);
  body.push(edge(idle, safe, { nodes, portFrom: idle.right, portTo: safe.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(safe.left[0], safe.left[1], 1, 0));
  body.push(edge(safe, batch, { nodes, portFrom: safe.right, portTo: batch.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(batch.left[0], batch.left[1], 1, 0));
  body.push(edge(batch, be, { nodes, portFrom: batch.right, portTo: be.left, pulse: true, dur: 0.9, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(be.left[0], be.left[1], 1, 0));

  // 左：长命 Pod 的保守量（N-sigma）
  body.push(rampCard(UID, 'panel', 36, 190, 316, 122));
  body.push(cap(52, 210, '给长命离线 Pod 的保守量（N-sigma 预测）', { size: 10, weight: '650' }));
  body.push(cap(52, 232, '预测峰值 = 均值 20 + 3×5 = 35 核', { mono: true, size: 9 }));
  body.push(cap(52, 250, '可回收 = 80 − 35 = 45 核', { mono: true, size: 9 }));
  body.push(cap(52, 268, '取小值 = min(45, 57.6) = 45 核 → mid-cpu 45000', { mono: true, size: 9 }));
  body.push(cap(52, 292, 'mid 45 < batch 48：命长要扛在线峰值回升', { size: 9, color: 'var(--seal-deep)' }));

  // 右：阈值 + 守恒
  body.push(rampCard(UID, 'panel', 368, 190, 316, 122));
  body.push(cap(384, 210, '阈值上限与守恒（命题 1）', { size: 10, weight: '650' }));
  body.push(cap(384, 232, '阈值 60%：96×0.6 = 57.6 ≥ 48，放行', { mono: true, size: 9 }));
  body.push(cap(384, 250, '承诺 80+48 = 128 > 物理 96（超卖比 1.33）', { mono: true, size: 9 }));
  body.push(cap(384, 268, '物理用量 20+48 = 68 ≤ 96，装得下', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(cap(384, 292, '在线用量回到 request → 闲置归零，必须收回', { size: 9, color: 'var(--seal-deep)' }));

  body.push(cap(36, 334, 'GPU 同理算得出闲置：(1−0.06)×100×0.8 = 75.2 GPU 的时间可让渡（式 5，ASI 在线推理 SM 中位 6%）', { size: 9.5 }));
  body.push(callout(36, 348, 648, [
    '但 GPU 不能立 batch-gpu：扩展资源是整数、requests=limits、不可超卖 —— GPU 闲置要靠共享策略兑现（1.2）',
    'reclaim 是条件让渡，条件是「在线持续低载」；超卖改的是准入计数，不是物理供给（与 1.2 time-slicing 同一件事）',
  ], { h: 42 }));
  body.push(cap(36, 410, '实现式与简化式的差别：Koordinator 算 limit − reservation（reservation 是按历史预测的未来用量，不是瞬时 usage）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 428, 'memory 阈值 65、policy usage（request 只回收未分配）；N-sigma v2 取节点级与逐 Pod 之和的较大者，更保守', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 444, body, { label: '算例节点 96 核分成在线实占 20、闲置 60、未分配 16；闲置乘安全系数 0.8 得可超卖 48 核即 batch-cpu 48000 milli 给离线 BE；长命 Pod 用 N-sigma 预测峰值 35 核得 mid 45 核更保守；阈值 96 乘 0.6 等于 57.6 放行，承诺 128 大于物理 96 但物理用量 68 不越界；GPU 闲置 75.2 靠共享策略兑现不能立 batch-gpu' }).svg();
}

/* ============================================================
 * 7.1 §5（afterHeading）— Katalyst 对照：超卖记在哪
 * ============================================================ */
function katalystContrast() {
  const UID = 'c7d';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'sand', 'cold', 'ok', 'hot', 'panel']));

  body.push(cap(36, 28, '同一份闲置，两种记法：Koordinator 立独立扩展资源，Katalyst 直接把节点可分配量放大', { size: 12.5, color: 'var(--ink-soft)' }));

  // 两条路线对照卡（左名右值四行）
  const rows = [
    ['超卖记在哪', '独立 batch/mid 扩展资源', '放大 allocatable + reclaimed'],
    ['kubelet', '兼容原生 + RuntimeProxy/NRI', 'QRM 扩展，需换增强版 K8S'],
    ['混部粒度', '单机混部 + 干扰检测抑制', '单机混部 + 整机潮汐独占'],
    ['隔离手段', 'Group Identity/RDT/PSI/CPI', 'cgroup/RDT/iocost/tc'],
  ];
  [['Koordinator（Alibaba）', 'cool', 36], ['Katalyst（ByteDance）', 'warm', 368]].forEach(([name, k, x], ci) => {
    body.push(rampCard(UID, k, x, 48, 316, 164));
    body.push(`<text class="dia-title" x="${x + 16}" y="70" font-size="12.5">${name}</text>`);
    rows.forEach(([lab, a, b], i) => {
      const y = 92 + i * 28;
      body.push(cap(x + 16, y, lab, { size: 8.5, color: 'var(--ink-faint)' }));
      body.push(cap(x + 300, y, ci === 0 ? a : b, { size: 8.8, anchor: 'end', color: 'var(--ink-soft)' }));
      if (i < 3) body.push(`<line class="dia-edge" x1="${x + 16}" y1="${y + 8}" x2="${x + 300}" y2="${y + 8}" stroke-dasharray="2 4" opacity="0.5"/>`);
    });
  });

  // 动态超卖比：配置上限 vs 实算
  body.push(cap(36, 236, 'Katalyst 的超卖比按负载实时算，不是写死一个比例：', { size: 9.5 }));
  body.push(rampCard(UID, 'panel', 36, 246, 648, 76));
  body.push(cap(52, 266, '配置上限 2.5', { mono: true, size: 9.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="150" y="256" width="300" height="14" rx="3"/>`);
  body.push(cap(458, 267, 'target load 0.6 · estimated cpuload 0.4 · sync 10s', { size: 8.5 }));
  body.push(cap(52, 292, '实算 cpu 1.54', { mono: true, size: 9.5, color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="150" y="282" width="185" height="14" rx="3" fill="url(#${UID}-hot)"/>`);
  body.push(cap(343, 293, 'memory 实算 1.93；低于配置值防过载', { size: 8.5 }));
  body.push(cap(52, 314, '空闲量 reclaimed = total − reserve，随负载波动（示例 44k→42k→40k millicpu）', { size: 8.5, color: 'var(--ink-faint)' }));

  // allocatable 放大示意（unit 3 px/核）
  body.push(cap(36, 344, '放大的是准入计数，不是物理核数：', { size: 9.5 }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="36" y="354" width="288" height="16" rx="3"/>`);
  body.push(cap(332, 366, '原生 96 核', { mono: true, size: 8.5 }));
  body.push(`<rect class="sig-bar" style="--i:0.4" x="36" y="376" width="443" height="16" rx="3" fill="var(--seal)" opacity="0.55"/>`);
  body.push(cap(487, 388, '96×1.54 ≈ 148 核（调度器看到的数）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));

  body.push(callout(36, 404, 648, [
    '整机潮汐（TideNodePool）是另一条路：一个节点同一时刻只跑在线或离线，独占无干扰，代价是每次切换要迁移作业（7.3 §5）',
    '选型：已有原生 K8S、要细粒度单机混部 → Koordinator；可换发行版、要低运维整机潮汐 → Katalyst（reserve offline 25%/online 10%）',
  ], { h: 42 }));
  return scene(720, 462, body, { label: 'Koordinator 与 Katalyst 两条路线对照：超卖记在哪、kubelet 是否要换增强版、混部粒度、隔离手段四行；Katalyst 动态超卖比配置上限 2.5 实算 cpu 1.54 memory 1.93 按负载下调，直接放大节点可分配量 96 到约 148 核只是准入计数；整机潮汐 TideNodePool 节点独占免干扰付迁移成本' }).svg();
}

/* ============================================================
 * 7.1 §6（afterHeading，新增）— 在线优先：分级让渡四级台阶
 * ============================================================ */
function onlinePriorityLadder() {
  const UID = 'c7q';
  const body = [];
  body.push(rampDefs(UID, ['ok', 'sand', 'warm', 'hot', 'seal', 'cool', 'panel']));

  body.push(cap(36, 28, '在线优先不是「离线随时可杀」：先看水位，超了先缩、再驱逐，最后才抢占', { size: 12.5, color: 'var(--ink-soft)' }));

  // 四级台阶（颜色由 calm → seal，代价递增）
  const steps = [
    ['ok', '水位内', '离线安心吃闲置', 'reclaim 守恒，在线无感'],
    ['sand', 'CPU 超 65%', '先缩离线可用核', 'CPU Suppress：cpuset 或 cfsQuota'],
    ['warm', '内存超 70%', '再驱逐离线 Pod', '先驱逐优先级低、用得多的'],
    ['hot', '在线 Pod 排队', '最后才抢占', 'PriorityClass：prod 压过 batch'],
  ];
  steps.forEach(([k, t1, t2, t3], i) => {
    const x = 36 + i * 162;
    body.push(rampCard(UID, k, x, 56, 150, 96));
    body.push(cap(x + 14, 76, `第 ${i + 1} 级`, { size: 8, color: 'var(--ink-faint)' }));
    body.push(`<text class="dia-title" x="${x + 14}" y="96" font-size="12">${t1}</text>`);
    body.push(`<text class="dia-title" x="${x + 14}" y="116" font-size="10.5" fill="${i === 3 ? 'var(--seal-deep)' : 'var(--ink)'}">${t2}</text>`);
    body.push(cap(x + 14, 134, t3, { size: 7.8 }));
    if (i < 3) {
      body.push(edge([x + 150, 104], [x + 162, 104], { pulse: true, dur: 1.0, delay: i * 0.35, uid: UID, eid: `s${i}` }));
      body.push(arrowHead(x + 162, 104, 1, 0));
    }
  });
  body.push(cap(36, 172, '两条水位线来自 Koordlet QoS Manager：cpuSuppressThresholdPercent 默认 65、memoryEvictThresholdPercent 默认 70（秒级检测）', { size: 9, color: 'var(--ink-faint)' }));

  // 调度器看真实用量，不看 request
  body.push(rampCard(UID, 'panel', 36, 188, 648, 104));
  body.push(cap(52, 208, '调度器扩展：按节点真实用量打分，不按 request', { size: 10.5, weight: '650' }));
  body.push(cap(150, 234, 'request 80 核', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="160" y="224" width="400" height="14" rx="3"/>`);
  body.push(cap(568, 235, '看起来满了', { size: 8.5 }));
  body.push(cap(150, 258, '实际只用 20 核', { mono: true, size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="248" width="100" height="14" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(268, 259, '其实很空 —— 负载感知调度把新 Pod 放这里，而不是误判满载', { size: 8.5 }));
  body.push(cap(52, 282, '另外三件：细粒度 CPU 编排（FullPCPUs 绑核 + NUMA 局部性）、差异化 SLO（cfs/LLC/内存带宽/网络/blkio）、job 调度（quota/gang/异构）', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 308, 648, [
    '两个量分开看：在线 request 容量管准入守恒（§4 命题 1），在线实际用量管放置与 reclaim 计算',
    '抑制与驱逐的延迟保护计算见 7.2；抢占的原生机制（nominatedNodeName / PDB best-effort）见 2.2',
  ], { h: 42 }));
  body.push(cap(36, 370, 'Katalyst Scheduler 走 scheduler v2 framework，混部 + 拓扑感知；两者都不替换 kube-scheduler 的框架接口', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 388, body, { label: '在线优先的四级让渡台阶：水位内离线安心吃闲置，CPU 超 65% 先缩离线可用核，内存超 70% 再驱逐离线 Pod，在线 Pod 排队最后才 PriorityClass 抢占；调度器按真实用量打分而非 request，request 80 核看起来满实际只用 20 核；request 容量管准入守恒、实际用量管放置与 reclaim' }).svg();
}

/* ============================================================
 * 7.1 §7（afterHeading）— 利用率提升怎么算 + 六个数字各自测什么
 * ============================================================ */
function utilizationCaliber() {
  const UID = 'c7e';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'hot', 'seal', 'panel', 'sand']));

  body.push(cap(36, 28, '混部利用率 = (在线实占 + 离线实占) ÷ 物理容量 —— 分母不是 request 之和', { size: 12.5, color: 'var(--ink-soft)' }));

  // 分池 vs 混部（unit 6.75 px/核）
  // unit 5.4583 px/核（524 px = 96 核）：20 → 109、48 → 262、28 → 153、76 → 415
  body.push(cap(150, 66, '分池：在线独占', { size: 9, anchor: 'end' }));
  body.push(`<rect x="160" y="56" width="109" height="18" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect class="dia-mx-off" x="269" y="56" width="415" height="18" rx="3"/>`);
  body.push(cap(556, 69, '20/96 ≈ 20.8%', { mono: true, size: 9.5, weight: '650' }));
  body.push(cap(150, 96, '混部：离线填 48', { size: 9, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect x="160" y="86" width="109" height="18" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="269" y="86" width="262" height="18" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="dia-mx-off" x="531" y="86" width="153" height="18" rx="3"/>`);
  body.push(cap(400, 99, '离线 48', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(36, 126, '(20 + 48) / 96 ≈ 70.8%，提升 3.4 倍；离线吃的是闲置 60 核里的 48 核，没挤在线实占的 20 核', { size: 9.5, color: 'var(--seal-deep)' }));
  body.push(callout(36, 138, 648, ['分母若误用 request 之和 128 核：68/128 ≈ 53.1%，利用率被人为压低 —— 超卖承诺不进分母'], { h: 26 }));

  // 六个一手数字：各自测什么
  body.push(rampCard(UID, 'panel', 36, 180, 648, 200));
  body.push(cap(52, 200, '集群级一手数字：六个数字测的不是同一个量，不能排成「收益排行榜」', { size: 10, weight: '650' }));
  const rows = [
    ['ByteDance Katalyst 博客', '23%→60%', '核心集群整体利用率（K8S+Yarn 联合管控）', '[C] 企业披露'],
    ['Alibaba Cluster Data', '10%→45%', '平均集群资源利用率（在离线混部）', '[C] 企业披露'],
    ['Koordinator 1.0 博客', '混部 CPU >50%', '只算混部 CPU，不是整体（双11 超千万核）', '[C] 企业披露'],
    ['Google EuroSys 21', '可用 CPU +10-16%', '多出来的可用 CPU，不是利用率绝对值', '[B] 论文'],
    ['Borg EuroSys 15', '~20% 负载 reclaimed', '工作负载占比；分池要多 20-30% 机器', '[B] 论文'],
    ['ASI OSDI 26', 'GPU 分配率 68%→93%', '分出去多少卡，不是干了多少活（SM 中位 6%）', '[B] 论文'],
  ];
  rows.forEach(([src, num, what, lvl], i) => {
    const y = 222 + i * 26;
    if (i % 2 === 0) body.push(`<rect x="44" y="${y - 12}" width="632" height="24" rx="4" fill="var(--paper-raised)" opacity="0.55"/>`);
    body.push(cap(52, y, src, { size: 8.5 }));
    body.push(cap(214, y, num, { mono: true, size: 8.8, color: 'var(--seal-deep)', weight: '650' }));
    body.push(cap(352, y, what, { size: 8.2 }));
    body.push(cap(676, y, lvl, { size: 7.8, anchor: 'end', color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 400, 'P90 不等于平均：MLaaS 8-GPU 机 P90 82%，而实例 SM 中位 0.042（少数满载拉高分位）；ACK demo 28%→86% 是演示环境', { size: 9, color: 'var(--ink-faint)' }));
  body.push(callout(36, 412, 648, ['收益结构 = 在线闲置 × 离线可填比例 × 安全折扣：式 (1) 的安全系数与 §6 的在线优先是旋钮，干扰隔离（7.2）决定能拧多大'], { h: 26 }));
  return scene(720, 454, body, { label: '混部利用率分子是在线实占加离线实占分母是物理容量：分池 20 除 96 约 20.8%，混部 20 加 48 除 96 约 70.8% 提升 3.4 倍，分母误用 request 之和 128 会压到 53.1%；六个集群级一手数字各自测什么不同不能排排行榜，ByteDance 整体利用率 Alibaba 平均利用率 Google 可用 CPU 多出量 Borg 负载占比 ASI GPU 分配率；P90 不等于平均' }).svg();
}

/* ============================================================
 * 7.2 §2（block 0）— 干扰五通道 + 隔离原语
 * ============================================================ */
function interferenceChannels() {
  const UID = 'c7f';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'hot', 'warm', 'sand', 'cold', 'ok', 'panel']));

  body.push(cap(36, 28, '同机在线离线抢的不是「CPU」一个抽象资源，而是五条物理通道 —— 每条各有隔离旋钮', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(rampCard(UID, 'panel', 36, 44, 648, 288));
  body.push(cap(107, 68, '在线 LS（8 核）', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(257, 68, '离线 BE（8 核）', { size: 9.5, anchor: 'middle', weight: '650' }));
  body.push(cap(520, 68, '隔离旋钮 / 抢的是什么', { size: 9.5, anchor: 'middle', weight: '650' }));
  const chans = [
    ['cool', 'CPU 时间', 'cgroup cpu.max / weight + Group Identity', '通道 1：排队等 CPU 的延迟'],
    ['warm', 'LLC 容量', 'RDT CAT（切 way 空间）', '通道 2：缓存被挤出去，miss 升'],
    ['hot', '内存带宽', 'RDT MBA（按时间节流）', '通道 3：内存带宽被吃满'],
    ['sand', '网络 / IO', 'cgroup io / tc', '通道 4：网络带宽与包率'],
    ['cold', 'GPU 共享', 'MIG / time-slicing（1.2）', '通道 5：SM 与显存带宽争用'],
  ];
  chans.forEach(([k, name, prim, desc], i) => {
    const y = 80 + i * 48;
    body.push(rampCard(UID, k, 52, y, 110, 36, 8));
    body.push(cap(107, y + 22, name, { size: 9.5, anchor: 'middle' }));
    body.push(rampCard(UID, k, 202, y, 110, 36, 8));
    body.push(cap(257, y + 22, name, { size: 9.5, anchor: 'middle' }));
    // 双向争用（静态虚线：干扰不是数据流）
    body.push(`<line class="dia-edge dash" x1="166" y1="${y + 18}" x2="198" y2="${y + 18}"/>`);
    body.push(arrowHead(198, y + 18, 1, 0));
    body.push(arrowHead(166, y + 18, -1, 0));
    body.push(cap(340, y + 15, prim, { size: 8.8, color: 'var(--ink-soft)' }));
    body.push(cap(340, y + 31, desc, { size: 8.2, color: 'var(--ink-faint)' }));
  });

  body.push(cap(36, 352, 'cgroup v2 限的是可计量的消耗：cpu.max "$MAX $PERIOD" / cpu.weight / memory.min·low 保护 / memory.high 节流（不 OOM）/ io', { size: 9 }));
  body.push(callout(36, 364, 648, [
    'cgroup 管不了 LLC 容量与内存带宽 —— cache way 和内存控制器不在它的计量对象里，通道 2/3 必须靠 Intel RDT（§3-§4）',
    '一个离线 Pod 可以同时被 cpu.max 限时间、CAT 限 way、MBA 限带宽，三者互不干扰；干扰也不是「资源不够」（那靠 reclaim，7.1）',
  ], { h: 42 }));
  body.push(cap(36, 426, '算例节点：16 物理核（在线 8 + 离线 8）、LLC 16 way × 1 MiB、内存峰值 100 GB/s（教学几何，取 kernel resctrl docs 的 SKL 量级）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 442, body, { label: '混部干扰五通道与隔离旋钮：CPU 时间用 cgroup cpu.max weight 加 Group Identity、LLC 容量用 RDT CAT 切 way 空间、内存带宽用 RDT MBA 按时间节流、网络 IO 用 cgroup io tc、GPU 共享用 MIG 或 time-slicing；在线与离线经共享物理通道双向争用；cgroup 管不了 LLC 与内存带宽必须靠 RDT，三个旋钮互不干扰' }).svg();
}

/* ============================================================
 * 7.2 §3（afterHeading）— CAT 切空间：16 way 怎么分 + miss
 * ============================================================ */
function catWayConservation() {
  const UID = 'c7g';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'hot', 'warm', 'sand', 'panel', 'seal']));

  body.push(cap(36, 28, 'CAT 切的是缓存空间：16 个 way 分给在线 12 个、离线 4 个，两边不重叠', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 56, 'LLC 16 way × 1 MiB = 16 MiB；CBM 是 16 位掩码，每个置位 bit 对应一个 way', { size: 9.5 }));
  // 16 way 格点：前 12 在线（冷），后 4 离线（朱砂）；sig-cell 依次亮起
  for (let j = 0; j < 16; j++) {
    const x = 36 + j * 40;
    const on = j < 12;
    body.push(`<rect class="sig-cell" style="--i:${(j * 0.12).toFixed(2)}" x="${x}" y="66" width="36" height="36" rx="4" fill="${on ? `url(#${UID}-cool)` : `url(#${UID}-hot)`}" stroke="${on ? '#aebcd2' : '#cf9d92'}" stroke-width="1.1"/>`);
    body.push(cap(x + 18, 88, `${j}`, { mono: true, size: 8, anchor: 'middle', color: on ? 'var(--ink-soft)' : 'var(--seal-deep)' }));
  }
  body.push(cap(274, 122, '在线 12 way = 12 MiB（bit 0-11，CBM 0x0fff）', { mono: true, size: 9, anchor: 'middle' }));
  body.push(cap(594, 122, '离线 4 way = 4 MiB（bit 12-15，0xf000）', { mono: true, size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 146, '按位或 0x0fff | 0xf000 = 0xffff（正好铺满 16 way）；按位与 = 0（不重叠，exclusive 模式）', { mono: true, size: 9 }));
  body.push(cap(36, 164, '命题 1：exclusive 下两组掩码不许有公共置位 bit，所以 way 数相加 ≤ 16；shareable（默认）允许重叠，重叠 way 双方都能填', { size: 9 }));

  // 左：miss 率（空间怎么变成时间）
  body.push(rampCard(UID, 'panel', 36, 180, 316, 122));
  body.push(cap(52, 200, '分到的空间不够装，就要去内存取（miss）', { size: 10, weight: '650' }));
  body.push(cap(52, 222, 'miss 比例 m = max(0, 1 − K/ω)', { mono: true, size: 9 }));
  body.push(cap(52, 244, '离线：4 MiB 装 16 MiB → m = 0.75', { mono: true, size: 9, color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="52" y="252" width="200" height="10" rx="3"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="52" y="252" width="150" height="10" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(52, 280, '在线：12 MiB 装 12 MiB → m = 0（恰好装下）', { mono: true, size: 9 }));
  body.push(cap(52, 296, '离线 75% 的 miss 就是它灌进内存通道的流量', { size: 8.5, color: 'var(--seal-deep)' }));

  // 右：平台百分比接口
  body.push(rampCard(UID, 'panel', 368, 180, 316, 122));
  body.push(cap(384, 200, 'Koordinator 用百分比配 way', { size: 10, weight: '650' }));
  body.push(cap(384, 222, 'catRangeStart/EndPercent 映射到 way', { size: 8.8 }));
  body.push(cap(384, 240, '离线默认 catRangeEndPercent 30（约 30% way）', { size: 8.8 }));
  body.push(cap(384, 258, '16×0.30 = 4.8 way → 平台按整数圆整', { mono: true, size: 8.8 }));
  body.push(cap(384, 276, '教学取干净的 4 way = 25% 便于计算', { size: 8.8 }));
  body.push(cap(384, 296, 'min_cbm_bits / sparse_masks=0 → 只能连续区间', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 318, 648, [
    '坑：把 CAT 当带宽隔离。少给 way 不是少给带宽 —— 离线 miss 升到 0.75，反而把更多流量灌进内存通道，带宽需求不降反升',
    '带宽要靠 MBA 单独节（§4）：CAT 管空间、MBA 管时间，两者方向相反，必须一起配',
  ], { h: 42 }));
  body.push(cap(36, 380, 'resctrl 写法（教学）：echo "L3:0=0fff" > p_on/schemata、echo "L3:0=f000" > p_be/schemata；exclusive 须先缩默认组避免重叠', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 396, body, { label: 'CAT 切缓存空间：LLC 16 way 每 way 1 MiB，在线 12 way CBM 0x0fff 离线 4 way 0xf000，按位或铺满 0xffff 按位与 0 不重叠；命题 1 exclusive 掩码不许公共置位 bit 所以 way 数相加不超过 16，shareable 允许重叠共享；miss 比例 m 等于 max 0 1 减 K 除 ω，离线 4 装 16 得 0.75 在线 12 装 12 得 0；少给 way 反而推高带宽需求' }).svg();
}

/* ============================================================
 * 7.2 §4（block 1）— CAT 与 MBA 经 miss 率耦合
 * ============================================================ */
function catMbaCoupling() {
  const UID = 'c7h';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'hot', 'sand', 'ok', 'panel', 'seal']));

  body.push(cap(36, 28, 'CAT 决定离线要多少带宽，MBA 决定它实际拿到多少 —— 两个旋钮经 miss 率咬在一起', { size: 12.5, color: 'var(--ink-soft)' }));

  const cat = node({ id: 'cat', x: 36, y: 56, w: 150, h: 48, role: 'proj', title: 'CAT 少给 way', sub: '离线只拿 4 个 way', titleSize: 10.5, subSize: 7.5 });
  const miss = node({ id: 'miss', x: 222, y: 56, w: 150, h: 48, role: 'data', title: 'miss 升到 0.75', sub: '1 − 4/16，装不下就去内存取', titleSize: 10.5, subSize: 7 });
  const demand = node({ id: 'demand', x: 408, y: 56, w: 180, h: 48, role: 'attn', title: '带宽需求 75 GB/s', sub: '0.75 × 饱和访问率 100', titleSize: 10.5, subSize: 7.5 });
  const mba = node({ id: 'mba', x: 36, y: 130, w: 150, h: 48, role: 'op', title: 'MBA 节流 50%', sub: '每核插入延迟，不是全局帽', titleSize: 10.5, subSize: 7 });
  const bcap = node({ id: 'bcap', x: 222, y: 130, w: 150, h: 48, role: 'norm', title: '聚合帽 40 GB/s', sub: '8 核 × 0.5 × 10 GB/s', titleSize: 10.5, subSize: 7.5 });
  const stall = node({ id: 'stall', x: 408, y: 130, w: 180, h: 48, role: 'attn', title: '离线被卡住', sub: '要 75 只给 40 → 访存排队', titleSize: 10.5, subSize: 7.5 });
  nodes.push(cat, miss, demand, mba, bcap, stall);
  body.push(cat.svg, miss.svg, demand.svg, mba.svg, bcap.svg, stall.svg);
  body.push(edge(cat, miss, { nodes, portFrom: cat.right, portTo: miss.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(miss.left[0], miss.left[1], 1, 0));
  body.push(edge(miss, demand, { nodes, portFrom: miss.right, portTo: demand.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(demand.left[0], demand.left[1], 1, 0));
  body.push(edge(mba, bcap, { nodes, portFrom: mba.right, portTo: bcap.left, pulse: true, dur: 1.0, delay: 0.2, uid: UID, eid: 'c' }));
  body.push(arrowHead(bcap.left[0], bcap.left[1], 1, 0));
  body.push(edge(bcap, stall, { nodes, portFrom: bcap.right, portTo: stall.left, pulse: true, dur: 1.0, delay: 0.5, uid: UID, eid: 'd' }));
  body.push(arrowHead(stall.left[0], stall.left[1], 1, 0));
  body.push(edge(demand, stall, { nodes, portFrom: demand.bottom, portTo: stall.top, pulse: true, dur: 0.9, delay: 0.8, uid: UID, eid: 'e' }));
  body.push(arrowHead(stall.top[0], stall.top[1], 0, 1));
  body.push(cap(508, 118, '耦合', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(36, 118, 'CAT 链：空间 → 需求', { size: 8.5, color: 'var(--ink-faint)' }));
  body.push(cap(36, 192, 'MBA 链：时间 → 供给', { size: 8.5, color: 'var(--ink-faint)' }));

  // 两配置对照
  body.push(rampCard(UID, 'panel', 36, 202, 648, 88));
  body.push(cap(52, 222, '两种配法，离线卡在不同地方（饱和访问率折合 100 GB/s，教学）', { size: 10, weight: '650' }));
  body.push(rampCard(UID, 'hot', 52, 232, 300, 46, 8));
  body.push(cap(66, 250, '少 way + 高 MBA：w=4 → m=0.75', { mono: true, size: 8.8 }));
  body.push(cap(66, 268, '要 75 > 帽 40 → 卡在内存带宽', { size: 8.8, color: 'var(--seal-deep)' }));
  body.push(rampCard(UID, 'ok', 368, 232, 300, 46, 8));
  body.push(cap(382, 250, '多 way + 低 MBA：w=12 → m=0.25', { mono: true, size: 8.8 }));
  body.push(cap(382, 268, '要 25 < 帽 40 → 带宽够，卡在缓存容量', { size: 8.8 }));

  // MBA 每核语义 + 绝对帽
  body.push(rampCard(UID, 'panel', 36, 306, 316, 112));
  body.push(cap(52, 326, 'MBA 是每核节流（命题 2）', { size: 10, weight: '650' }));
  body.push(cap(52, 348, '离线 8×0.5×10 = 40 ≤ 峰值 100', { mono: true, size: 8.8 }));
  body.push(cap(52, 366, '在线 8 核全速 = 80；帽和 120 > 100', { mono: true, size: 8.8 }));
  body.push(cap(52, 384, '同时饱和仍会抢物理带宽（帽是上限不是保证）', { size: 8.3 }));
  body.push(cap(52, 404, '扩核 8→16：帽变 80，要守 40 须把百分比降到 25%', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(rampCard(UID, 'panel', 368, 306, 316, 112));
  body.push(cap(384, 326, '要绝对带宽帽，用软件控制器', { size: 10, weight: '650' }));
  body.push(cap(384, 348, 'mba_MBps：MBM 读实际带宽、反馈调百分比', { size: 8.5 }));
  body.push(cap(384, 366, '保证实际 < 指定值（MiBps 绝对接口）', { size: 8.5 }));
  body.push(cap(384, 384, 'Koordinator mbaPercent 默认 100（只节 CAT）', { size: 8.5 }));
  body.push(cap(384, 404, '在线 12 way → miss 0 → 需求低 → 延迟稳', { size: 8.3, color: 'var(--seal-deep)' }));

  body.push(callout(36, 434, 648, ['坑：把 mbaPercent 50 当成全局帽 50 GB/s —— 聚合随核数线性放大，扩核必须同步下调百分比才守得住'], { h: 26 }));
  body.push(cap(36, 478, 'kernel SKL 示例：20 线程各 50% 每核 5 GB/s = 100 GB/s，正好打满 L3 external —— 百分比才一半，带宽已经没了', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 494, body, { label: 'CAT 空间与 MBA 时间经 miss 率耦合：CAT 少给 way 使离线 miss 0.75 带宽需求 75 GB/s，MBA 节流 50% 聚合帽 8 乘 0.5 乘 10 等于 40 GB/s，要 75 只给 40 离线被卡住；多 way 12 时 miss 0.25 需求 25 小于帽 40 带宽够；命题 2 MBA 每核节流聚合随核数线性，帽和 120 大于峰值 100 同时饱和仍争用，扩核须降百分比，mba_MBps 给绝对帽' }).svg();
}

/* ============================================================
 * 7.2 §5（afterHeading）— 隔离强度与离线吞吐的反向曲线
 * ============================================================ */
function paretoTradeoff() {
  const UID = 'c7i';
  const body = [];
  body.push(rampDefs(UID, ['panel', 'cool', 'hot', 'seal']));
  body.push(`<defs><linearGradient id="${UID}-plat" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#ecf2ec"/><stop offset="1" stop-color="#f7edde"/></linearGradient></defs>`);

  body.push(cap(36, 28, '同一个旋钮两边反向：离线 way 给得越多，在线达标率越低、离线吞吐越高', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(rampCard(UID, 'panel', 36, 44, 648, 232));

  // 坐标：w_BE 0..16 → x80..640（35 px/way）；A_on 0..1 与 TP 0..100 → y240..60
  const X = (w) => 80 + 35 * w, YA = (a) => 240 - 180 * a, YT = (t) => 240 - 1.8 * t;
  // 满达标平台区（w ≤ 7）淡色底
  body.push(`<rect x="80" y="60" width="${X(7) - 80}" height="180" fill="url(#${UID}-plat)" opacity="0.7"/>`);
  body.push(`<line class="dia-edge strong" x1="80" y1="240" x2="640" y2="240"/>`);
  body.push(`<line class="dia-edge" x1="80" y1="240" x2="80" y2="60"/>`);
  body.push(`<line class="dia-edge" x1="640" y1="240" x2="640" y2="60"/>`);
  [[0, '0'], [4, '4'], [7, '7'], [8, '8'], [12, '12'], [16, '16']].forEach(([w, lab]) => {
    body.push(`<line class="dia-edge" x1="${X(w)}" y1="235" x2="${X(w)}" y2="245"/>`);
    body.push(cap(X(w), 258, lab, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(360, 272, '离线分到的 way 数 w_BE（MBA 给满 100%）', { size: 8.5, anchor: 'middle' }));
  [['1.0', 60], ['0.5', 150], ['0', 240]].forEach(([lab, y]) => body.push(cap(74, y + 3, lab, { mono: true, size: 8, anchor: 'end' })));
  body.push(cap(44, 54, '在线达标率', { size: 8.5 }));
  [['100', 60], ['50', 150], ['0', 240]].forEach(([lab, y]) => body.push(cap(646, y + 3, lab, { mono: true, size: 8 })));
  body.push(cap(646, 54, '离线吞吐', { size: 8.5 }));

  const aPts = [[0, 1], [4, 1], [7, 1], [8, 0.9], [12, 0.643], [16, 0.5]].map(([w, a]) => [X(w), YA(a)]);
  const tPts = [[0, 0], [4, 25], [7, 43.75], [8, 50], [12, 75], [16, 100]].map(([w, t]) => [X(w), YT(t)]);
  const dA = smoothPath(aPts), dT = smoothPath(tPts);
  body.push(`<path class="dia-edge strong" d="${dA}" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(`<path class="dia-edge strong" d="${dT}" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(easePulse(dA, 0.2, 2.4));
  body.push(easePulse(dT, 0.6, 2.4));
  body.push(`<line class="dia-edge dash" x1="${X(7)}" y1="60" x2="${X(7)}" y2="240" style="stroke:var(--seal)"/>`);
  body.push(`<line class="dia-edge dash" x1="80" y1="${YT(43.75)}" x2="${X(7)}" y2="${YT(43.75)}" style="stroke:var(--seal)"/>`);
  body.push(`<circle cx="${X(7)}" cy="${YT(43.75)}" r="4.2" fill="var(--seal)"/>`);
  body.push(cap(X(7), 52, 'w=7：达标率还满格的最后一格', { size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(X(7) - 6, YT(43.75) - 6, '离线吞吐封顶 43.75', { size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${X(8)}" cy="${YA(0.9)}" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(X(8) + 6, YA(0.9) - 4, '容忍 10% 违约 → w=8、吞吐 50', { size: 8 }));
  body.push(cap(150, 226, '这一段在线全达标（平台区）', { size: 8.5, anchor: 'middle' }));

  // 图例 + 网格点
  body.push(`<line class="dia-edge strong" x1="36" y1="292" x2="58" y2="292" style="stroke:var(--ink);stroke-width:1.8"/>`);
  body.push(cap(64, 295, '在线 SLO 达标率 A_on', { size: 9 }));
  body.push(`<line class="dia-edge strong" x1="220" y1="292" x2="242" y2="292" style="stroke:var(--seal);stroke-width:1.8"/>`);
  body.push(cap(248, 295, '离线吞吐 TP_BE', { size: 9 }));
  body.push(cap(400, 295, '表中四点：w 2/4/8/12 → 达标率 1/1/0.9/0.643、吞吐 12.5/25/50/75', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 308, 648, [
    '工程选点要扫全网格：达标率满格一直延续到 w=7（在线 9 way、miss 0.25、延迟 15.0 ms 恰好触预算），不是表里的 4',
    '所以硬 SLO（达标率 ≥0.99）下离线上界是 7、吞吐封顶 43.75；w<7 的配置被 7 支配（同样达标、离线吞吐更高）',
  ], { h: 42 }));
  body.push(cap(36, 370, '两个旋钮分工不对称：在线链只含 way 数（miss），不含 MBA —— 算例假设在线装得下；在线若带宽敏感，MBA 也会拖慢它（§4）', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 388, '教学模型（min 吞吐 + 线性延迟惩罚），不是实测；结构与 1.2 §7 GPU 共享「隔离换利用率」相同，实测关系由 CPI/PSI 标定（§8）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 404, body, { label: '隔离强度与离线吞吐反向曲线：在线达标率对离线 way 数非增、离线吞吐非减，Pareto 前沿；全网格扫描达标率满格平台延续到 w 等于 7，硬 SLO 达标率大于等于 0.99 时离线上界 7 吞吐封顶 43.75 不是 4，容忍 10% 违约可取 w 8 吞吐 50；平台区 w 小于 7 被 7 支配；教学模型非实测' }).svg();
}

/* ============================================================
 * 7.2 §6（afterHeading）— CPU suppress 三档 + memory QoS
 * ============================================================ */
function cpuSuppressMemQos() {
  const UID = 'c7j';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'hot', 'seal', 'warm', 'panel', 'ok']));

  body.push(cap(36, 28, 'CPU 水位超了先压离线：在线用量在阈值内就全额保住，超了阈值压尽离线也救不了', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 54, '离线可用核 = max(0, 阈值 − 在线用量)；算例 16 核 × 0.65 = 阈值 10.4 核（unit 30 px/核）', { mono: true, size: 9 }));
  const thrX = 150 + 10.4 * 30; // 462
  const cases = [[8, 2.4, 70, '在线 8 核全保，离线限 2.4', false], [10, 0.4, 100, '在线 10 核全保，离线只剩 0.4', false], [12, 0, 130, '离线压到 0，在线 12 核自己超阈值', true]];
  cases.forEach(([don, cbe, y, note, hot]) => {
    body.push(cap(140, y + 14, `在线 ${don} 核`, { mono: true, size: 8.5, anchor: 'end' }));
    body.push(`<rect x="150" y="${y}" width="${don * 30}" height="20" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
    if (cbe > 0) body.push(`<rect class="sig-bar" style="--i:${(0.2 + y / 400).toFixed(2)}" x="${150 + don * 30}" y="${y}" width="${cbe * 30}" height="20" rx="3" fill="url(#${UID}-seal)"/>`);
    body.push(cap(150 + don * 30 + cbe * 30 + 8, y + 14, note, { size: 8.3, color: hot ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(`<line class="dia-edge dash" x1="${thrX}" y1="64" x2="${thrX}" y2="156" style="stroke:var(--seal)"/>`);
  body.push(cap(thrX, 170, '阈值 10.4 核', { mono: true, size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(cap(36, 190, '命题 4 的保障有条件：保「在线不超阈值时不被离线挤」，不保「在线超阈值时仍达标」—— 后者要扩容或降载（8.3）', { size: 9 }));

  // memory QoS + evict
  body.push(rampCard(UID, 'panel', 36, 204, 316, 136));
  body.push(cap(52, 224, 'Memory QoS：给在线留内存，让离线先被回收', { size: 9.8, weight: '650' }));
  body.push(cap(52, 246, 'memory.min/low 保护 · memory.high 节流', { size: 8.5 }));
  body.push(cap(52, 264, 'wmarkRatio 95（异步回收水位）', { size: 8.5 }));
  body.push(cap(52, 282, 'wmarkMinAdj：在线 −25 / 离线 +50（离线先回收）', { size: 8.3 }));
  body.push(cap(52, 304, '官方 redis + stress 实测（企业披露）：', { size: 8.5 }));
  body.push(cap(52, 322, '延迟 51.32→47.25 ms（−7.9%）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 338, '吞吐 149.0→161.9 MB/s（+8.7%）', { mono: true, size: 8.5, color: 'var(--seal-deep)' }));
  body.push(rampCard(UID, 'panel', 368, 204, 316, 136));
  body.push(cap(384, 224, '兜底驱逐 + suppress 的两把刀', { size: 9.8, weight: '650' }));
  body.push(cap(384, 246, 'memoryEvictThresholdPercent 默认 70', { size: 8.5 }));
  body.push(cap(384, 264, '按 priority 升序 + usage 降序驱逐离线', { size: 8.5 }));
  body.push(cap(384, 282, '驱逐到安全水位为止（秒级检测）', { size: 8.5 }));
  body.push(cap(384, 304, 'CPU Suppress policy 二选一：', { size: 8.5 }));
  body.push(cap(384, 322, 'cpuset 缩离线绑核范围 / cfsQuota 缩 cpu.max', { size: 8.3 }));
  body.push(cap(384, 338, '建议阈值与超卖模型的 reserved 水位同值', { size: 8.3, color: 'var(--ink-faint)' }));

  body.push(callout(36, 356, 648, [
    '坑：把 suppress 当在线容量的万能保险 —— 在线自己超阈值时离线已压到 0，延迟照样涨；干扰隔离不替代容量规划',
    '在线优先两层（7.1 §6）：调度层 PriorityClass 抢占 + 节点层 CPU Suppress 65 / Memory Evict 70，分级让渡不是随时可杀',
  ], { h: 42 }));
  return scene(720, 414, body, { label: 'CPU suppress 三档：离线可用核等于 max 0 阈值减在线用量，16 核阈值 10.4，在线 8 核时离线限 2.4、在线 10 核时离线 0.4、在线 12 核超阈值离线压到 0 仍不保在线；命题 4 保障有条件；memory QoS 用 memory.min low 保护 high 节流 wmarkMinAdj 在线负 25 离线正 50，redis 延迟 51.32 到 47.25 毫秒吞吐 149 到 161.9 MB/s；Memory Evict 阈值 70 兜底驱逐' }).svg();
}

/* ============================================================
 * 7.2 §7（afterHeading，新增）— GPU 共享干扰：三种策略的隔离与密度
 * ============================================================ */
function gpuSharingInterference() {
  const UID = 'c7r';
  const body = [];
  body.push(rampDefs(UID, ['ok', 'hot', 'sand', 'cool', 'panel', 'seal']));

  body.push(cap(36, 28, 'GPU 这条通道怎么隔离：物理切片买确定性，时分复用买利用率，两者不可兼得', { size: 12.5, color: 'var(--ink-soft)' }));

  // 三策略卡：密度 + 利用率条 + 四重隔离判定
  const cards = [
    ['ok', 'MIG single 7×1g.10gb', 56, 0.08, 'SM 侧 0.08（占空比保持）', ['有', '有', '有', '有'], '显存搁浅 24 GB/卡 = 30%'],
    ['hot', 'time-slicing r=10', 80, 0.80, '物理利用率 0.80（统计复用）', ['无', '无', '无', '无'], '全显存可见、共担错误'],
    ['sand', 'MPS r=4', 32, 0.32, '物理利用率 0.32', ['逻辑', '有', '无', '无'], '有内存保护、无错误隔离'],
  ];
  cards.forEach(([k, name, density, util, utilNote, iso, cost], i) => {
    const x = 36 + i * 216;
    body.push(rampCard(UID, k, x, 52, 216, 176));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="74" font-size="10">${name}</text>`);
    body.push(cap(x + 14, 96, '每节点 replica 数', { size: 8.5, color: 'var(--ink-faint)' }));
    body.push(`<text class="dia-title dia-mono" x="${x + 14}" y="120" font-size="19" fill="${i === 1 ? 'var(--seal-deep)' : 'var(--ink)'}">${density}</text>`);
    body.push(cap(x + 60, 120, utilNote, { size: 7.8 }));
    body.push(`<rect class="dia-bar dia-bar-soft" x="${x + 14}" y="130" width="188" height="10" rx="3"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.25).toFixed(2)}" x="${x + 14}" y="130" width="${188 * util}" height="10" rx="3" fill="${i === 1 ? 'var(--seal)' : '#aebcd2'}"/>`);
    ['SM', '显存', '带宽', '错误'].forEach((lab, j) => {
      const cx = x + 14 + j * 48;
      const yes = iso[j] === '有';
      body.push(`<rect x="${cx}" y="150" width="42" height="30" rx="6" fill="${yes ? 'var(--paper-raised)' : 'none'}" stroke="${yes ? '#a9bfa9' : 'var(--rule)'}" stroke-width="1"/>`);
      body.push(cap(cx + 21, 162, lab, { size: 7.5, anchor: 'middle', color: 'var(--ink-faint)' }));
      body.push(cap(cx + 21, 175, iso[j], { size: 8.5, anchor: 'middle', color: yes ? 'var(--ink-soft)' : 'var(--seal-deep)', weight: '650' }));
    });
    body.push(cap(x + 14, 198, '代价：', { size: 8, color: 'var(--ink-faint)' }));
    body.push(cap(x + 14, 214, cost, { size: 8.2, color: 'var(--seal-deep)' }));
  });

  // 两条子通道
  body.push(rampCard(UID, 'panel', 36, 244, 648, 76));
  body.push(cap(52, 264, 'GPU 干扰的两条子通道', { size: 10, weight: '650' }));
  body.push(cap(52, 286, 'SM 争用：time-slicing 公平分，每进程拿 1/k_rep；算力守恒 Σ TP_i ≤ TP_solo（1.2 命题 1）', { size: 8.8 }));
  body.push(cap(52, 306, '显存带宽争用 + 共担错误：GPU 级致命错误波及卡上全部 replica（1.2 坑注）；MIG 用物理切片把这两条隔断', { size: 8.8 }));

  body.push(callout(36, 336, 648, [
    '结构与 §5 的 CAT/MBA 相同：硬隔离（MIG / CAT exclusive）保确定性、代价是搁浅或离线饿；软隔离保利用率、代价是干扰',
    '算例负载：8 GB 常驻、占空比 0.08（教学假设）；GPU 侧干扰检测（DCGM SM activity / 显存带宽）归 8.1，守恒命题见 1.2 不重推',
  ], { h: 42 }));
  return scene(720, 394, body, { label: 'GPU 共享干扰三种策略对照：MIG single 7 乘 1g.10gb 每节点 56 replica SM 侧利用率 0.08 四重隔离全有代价显存搁浅 30%，time-slicing r 10 密度 80 物理利用率 0.80 零隔离共担错误，MPS r 4 密度 32 利用率 0.32 逻辑 SM 隔离有内存保护无错误隔离；两条子通道 SM 争用与显存带宽加共担错误；硬隔离保确定性软隔离保利用率' }).svg();
}

/* ============================================================
 * 7.2 §8（block 2）— 检测-抑制闭环
 * ============================================================ */
function detectionSuppressionLoop() {
  const UID = 'c7k';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['cool', 'sand', 'hot', 'ok', 'panel', 'seal']));

  body.push(cap(36, 28, '干扰还是发生了怎么办：检测 → 决策 → 抑制 → 验证，把静态配置变成动态反馈', { size: 12.5, color: 'var(--ink-soft)' }));

  const detect = node({ id: 'detect', x: 36, y: 56, w: 140, h: 64, role: 'data', title: '检测', sub: 'Perf Collector：CPI 升 / PSI 压力', titleSize: 11, subSize: 7 });
  const decide = node({ id: 'decide', x: 204, y: 56, w: 140, h: 64, role: 'proj', title: '决策', sub: 'QoS Manager 按 priority 仲裁', titleSize: 11, subSize: 7 });
  const suppress = node({ id: 'suppress', x: 372, y: 56, w: 140, h: 64, role: 'attn', title: '抑制', sub: '缩离线核 / 驱逐 / 收紧 way', titleSize: 11, subSize: 7 });
  const verify = node({ id: 'verify', x: 540, y: 56, w: 140, h: 64, role: 'norm', title: '验证', sub: 'CPI/PSI 回落 · 延迟回预算', titleSize: 11, subSize: 7 });
  nodes.push(detect, decide, suppress, verify);
  body.push(detect.svg, decide.svg, suppress.svg, verify.svg);
  body.push(edge(detect, decide, { nodes, portFrom: detect.right, portTo: decide.left, pulse: true, dur: 1.0, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(decide.left[0], decide.left[1], 1, 0));
  body.push(edge(decide, suppress, { nodes, portFrom: decide.right, portTo: suppress.left, pulse: true, dur: 1.0, delay: 0.3, uid: UID, eid: 'b' }));
  body.push(arrowHead(suppress.left[0], suppress.left[1], 1, 0));
  body.push(edge(suppress, verify, { nodes, portFrom: suppress.right, portTo: verify.left, pulse: true, dur: 1.0, delay: 0.6, uid: UID, eid: 'c' }));
  body.push(arrowHead(verify.left[0], verify.left[1], 1, 0));
  const fb = 'M610 120 V162 H106 V120';
  body.push(`<path class="dia-edge dash" d="${fb}"/>`);
  body.push(arrowHead(106, 120, 0, -1));
  body.push(easePulse(fb, 0.9, 2.0));
  body.push(cap(358, 178, '在线 SLO 恢复后回到检测，闭环持续跑', { size: 8.5, anchor: 'middle' }));
  body.push(cap(120, 142, '抑制动作就是 §3-§6 的旋钮（CPU Suppress / Memory Evict / resctrl 收紧）', { size: 8.3 }));

  body.push(rampCard(UID, 'panel', 36, 196, 316, 124));
  body.push(cap(52, 216, '检测面：CPI + PSI（默认关，按需开）', { size: 9.8, weight: '650' }));
  body.push(cap(52, 238, 'CPI（perf PMU）：每指令周期数，访存 stall 升它就升', { size: 8 }));
  body.push(cap(52, 256, 'PSI（Anolis）：CPU/内存/IO 压力停滞时间占比', { size: 8 }));
  body.push(cap(52, 274, 'CPI 每 60 s 采 10 s 窗；PSI 每 10 s', { size: 8 }));
  body.push(cap(52, 296, '采集开销（企业披露）：RSS 341→366 MiB（+7.3%）', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(52, 312, 'CPU 0.5→0.6 core（+20%）；节点 sys/user 无显著升', { size: 8 }));
  body.push(rampCard(UID, 'panel', 368, 196, 316, 124));
  body.push(cap(384, 216, '预测式抑制：把检测提前到干扰发生前', { size: 9.8, weight: '650' }));
  body.push(cap(384, 238, 'C-Koordinator：CPI 作干扰度量 + 多维预测', { size: 8 }));
  body.push(cap(384, 256, '预测准确率 >90.3% · RT 改善 16.7-36.1%', { size: 8, color: 'var(--seal-deep)' }));
  body.push(cap(384, 274, '反应式：检测 10 s + 抑制秒级 → 约 10 s 暴露窗', { size: 8 }));
  body.push(cap(384, 296, '这 10 s 里在线延迟已经尖峰过了', { size: 8 }));
  body.push(cap(384, 312, '所以反应式保「持续干扰不累积」，不保「瞬时不尖峰」', { size: 8 }));

  body.push(callout(36, 336, 648, [
    'SLO 保障的结构：选达标率目标 0.99 → 反推离线 way 上界 7（§5）→ 离线吞吐封顶 43.75；闭环在负载抖动时把达标率拉回目标',
    '与 3.4 故障检测-恢复闭环结构相同、对象不同：那边治硬件故障（cordon/drain/重启），这边治性能干扰 —— 干扰不杀节点，只压离线',
  ], { h: 42 }));
  body.push(cap(36, 398, '容量侧（在线该 request 多少、headroom 多少）归 8.3；闭环时延怎么进 goodput 归 8.2', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 414, body, { label: '干扰检测抑制闭环四环：检测 Perf Collector 看 CPI 升与 PSI 压力，决策 QoS Manager 按 priority 仲裁，抑制缩离线核驱逐或收紧 resctrl，验证 CPI PSI 回落延迟回预算，反馈回环持续跑；检测面 CPI 每 60 秒采 10 秒窗 PSI 每 10 秒默认关，开销 RSS 341 到 366 MiB；C-Koordinator 预测准确率大于 90.3% 压缩约 10 秒暴露窗；SLO 结构选达标率 0.99 反推离线上界 7 吞吐封顶 43.75' }).svg();
}

/* ============================================================
 * 7.3 §2（afterHeading）— 一卡三读数 + 四个量各回答什么
 * ============================================================ */
function metricFamilyFleet() {
  const UID = 'c7l';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'hot', 'warm', 'sand', 'panel', 'seal', 'ok']));

  body.push(cap(36, 28, '「利用率」不是一个量：同一张卡，显存快满、计算很闲、功耗只到一半', { size: 12.5, color: 'var(--ink-soft)' }));

  // 左：一卡三读数（H100 80 GB，教学取值）
  body.push(rampCard(UID, 'panel', 36, 48, 316, 190));
  body.push(cap(52, 68, '一卡三读数（H100 SXM5 80 GB，教学）', { size: 10, weight: '650' }));
  const gauges = [
    ['cool', '显存容量占用 · 字节比', '72/80 GiB', 0.9, 92],
    ['hot', 'SM activity · 时间比', 'field 1002', 0.35, 124],
    ['warm', '板级功率 · W', '350/700 W', 0.5, 156],
  ];
  gauges.forEach(([k, name, tag, v, y], i) => {
    body.push(cap(52, y, name, { size: 9 }));
    body.push(cap(336, y, tag, { mono: true, size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(`<rect class="dia-bar dia-bar-soft" x="52" y="${y + 6}" width="200" height="12" rx="3"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="52" y="${y + 6}" width="${200 * v}" height="12" rx="3" fill="url(#${UID}-${k})"/>`);
    body.push(cap(260, y + 16, `${v}`, { mono: true, size: 9, weight: '650', color: i === 1 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });
  body.push(cap(52, 190, '容量被权重占住、算力大量空闲 → 正是 reclaim 候选', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(52, 208, '只看容量 0.9 就判「满载」，会错失这块空闲算力', { size: 8.5 }));
  body.push(cap(52, 226, '坑：1614 名字像「显存用了多少」，其实测接口活跃', { size: 8.3, color: 'var(--seal-deep)' }));

  // 右：四个量各回答什么
  body.push(rampCard(UID, 'panel', 368, 48, 316, 190));
  body.push(cap(384, 68, '四个量，四个问题（DCGM field-ID 主键）', { size: 10, weight: '650' }));
  const fam = [
    ['SM activity', '1002 / 1001', '时间比', '算力是否真在干活'],
    ['显存容量占用', '1627 / 1625', '字节比', '还能装多少权重/KV'],
    ['显存接口活跃', '1005 / 1614', '时间比', '访存是不是瓶颈'],
    ['功耗 / 能耗', '155 / 1611', 'W / J', '供电散热与能效'],
  ];
  fam.forEach(([name, ids, dim, q], i) => {
    const y = 90 + i * 30;
    body.push(cap(384, y, name, { size: 8.8, weight: '650' }));
    body.push(cap(668, y, ids, { mono: true, size: 8, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(cap(384, y + 14, `${dim} · ${q}`, { size: 8.2 }));
  });
  body.push(cap(384, 216, '第五个量：分配率 = 分出去多少卡，不测干了多少活', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(cap(384, 232, '分配与使用的差额，正是混部与潮汐的空间', { size: 8.5 }));

  // 一手证据：分配 ≠ 使用
  body.push(dualCard(UID, 'cool', 36, 254, 316, 62, 'MLaaS（6000+ GPU 两月）', '实例 SM 中位 0.042，请求中位 0.5 GPU', '约 1/12', '零头在干活'));
  body.push(dualCard(UID, 'hot', 368, 254, 316, 62, 'ASI（155410 GPU / 6 月）', '在线推理 SM 中位 6%；SpotGPU 分配率 68%→93%', '93% 是分配率', '不是有效利用率'));

  body.push(callout(36, 332, 648, [
    '报利用率前先问三件事：测时间还是空间（SM activity vs 容量占用）？分配还是使用？均值还是分位（P90 82% ≠ 平均）？',
    '三问不对齐，两个「利用率」数字不可比；本章默认 SM activity（1002），换量处一句话声明（语义见 gpu 11.2 §9）',
  ], { h: 42 }));
  body.push(cap(36, 394, '利用率 ≠ goodput ≠ MFU：利用率计「忙」、goodput 计「有效」、MFU 计「算力」；通信 kernel 占 SM 但不产模型 FLOPs', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 410, body, { label: '同一张 H100 卡三个读数：显存容量占用 72 除 80 等于 0.9 字节比、SM activity 0.35 时间比、板级功率 350 除 700 等于 0.5，容量快满计算空闲是 reclaim 候选；四个量各回答一个问题 SM activity 1002 容量 1627 1625 接口活跃 1005 1614 功耗 155 1611，第五个量分配率测分出去多少卡；MLaaS 实例 SM 中位 0.042 请求 0.5，ASI 在线推理 SM 中位 6% 分配率 68 到 93 不是有效利用率；报利用率前三问时间还是空间分配还是使用均值还是分位' }).svg();
}

/* ============================================================
 * 7.3 §3（afterHeading，新增）— fleet 两层加权聚合
 * ============================================================ */
function fleetAggregation() {
  const UID = 'c7s';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'hot', 'sand', 'panel', 'seal', 'ok']));

  body.push(cap(36, 28, '单卡读数怎么聚成 fleet 数字：先按时间平均，再按卡加权 —— 按节点平均会算错', { size: 12.5, color: 'var(--ink-soft)' }));

  // 两层加权链
  const t1 = node({ id: 't1', x: 36, y: 52, w: 200, h: 56, role: 'data', title: '第一层：时间平均', sub: '每卡窗口内每个时刻等权（式 1）', titleSize: 10.5, subSize: 7.5 });
  const t2 = node({ id: 't2', x: 272, y: 52, w: 200, h: 56, role: 'proj', title: '第二层：空间加权', sub: '每卡等权 w_i = 1/n_GPU（式 2）', titleSize: 10.5, subSize: 7.5 });
  const t3 = node({ id: 't3', x: 508, y: 52, w: 176, h: 56, role: 'attn', title: '= busy 时间占比', sub: '总 busy ÷ 总可用（式 3）', titleSize: 10.5, subSize: 7.5 });
  nodes.push(t1, t2, t3); body.push(t1.svg, t2.svg, t3.svg);
  body.push(edge(t1, t2, { nodes, portFrom: t1.right, portTo: t2.left, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(t2.left[0], t2.left[1], 1, 0));
  body.push(edge(t2, t3, { nodes, portFrom: t2.right, portTo: t3.left, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(t3.left[0], t3.left[1], 1, 0));
  body.push(cap(36, 126, '采样要均匀：15 s 采样、1 h 窗口取 240 个样本平均；只挑忙时采会系统性高估（gpu 11.2 §9 采样纪律）', { size: 9, color: 'var(--ink-faint)' }));

  // 昼/夜 busy 开销计算（本章设定 4096 卡）
  body.push(rampCard(UID, 'panel', 36, 140, 648, 106));
  body.push(cap(52, 160, '代入本章设定：推理 1024 卡（昼 0.5 / 夜 0.1）+ 训练 3072 卡（全天 0.85）', { size: 9.8, weight: '650' }));
  body.push(cap(150, 186, '昼 busy', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.2" x="160" y="176" width="230" height="14" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(398, 187, '6144 + 31334.4 = 37478.4 GPU·h', { mono: true, size: 8.5 }));
  body.push(cap(150, 210, '夜 busy', { mono: true, size: 9, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.35" x="160" y="200" width="200" height="14" rx="3" fill="url(#${UID}-cool)"/>`);
  body.push(cap(368, 211, '1228.8 + 31334.4 = 32563.2 GPU·h', { mono: true, size: 8.5 }));
  body.push(cap(52, 236, '日 busy 70041.6 ÷ 总可用 4096×24 = 98304 → fleet 日平均 0.7125（SM activity）', { mono: true, size: 9.5, color: 'var(--seal-deep)', weight: '650' }));

  // 节点等权反例
  body.push(rampCard(UID, 'panel', 36, 262, 648, 106));
  body.push(cap(52, 282, '反例：节点卡数不等时，按节点平均会低估', { size: 9.8, weight: '650' }));
  body.push(cap(52, 304, '节点 A 8 卡 0.9、节点 B 4 卡 0.1', { size: 8.8 }));
  body.push(cap(330, 304, '按节点平均 (0.9+0.1)/2', { mono: true, size: 8.5, anchor: 'end' }));
  body.push(`<rect class="sig-bar" style="--i:0.5" x="340" y="294" width="150" height="12" rx="3" fill="#c9c4b8"/>`);
  body.push(cap(498, 304, '0.5', { mono: true, size: 9, weight: '650' }));
  body.push(cap(330, 328, '按卡加权 (8×0.9+4×0.1)/12', { mono: true, size: 8.5, anchor: 'end', color: 'var(--seal-deep)' }));
  body.push(`<rect class="sig-bar" style="--i:0.65" x="340" y="318" width="190" height="12" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(cap(538, 328, '0.6333', { mono: true, size: 9, weight: '650', color: 'var(--seal-deep)' }));
  body.push(cap(52, 352, '偏差 −0.1333：小节点被当成和大节点一样重 —— 异构 fleet 必须按卡（或按算力）加权', { size: 8.8, color: 'var(--seal-deep)' }));

  body.push(callout(36, 384, 648, ['忙不等于有效：故障重启期间卡可能仍在「忙」（重载、重建连接）但不产出训练 —— goodput 分解归 8.2，MFU 聚合归 8.1'], { h: 26 }));
  return scene(720, 426, body, { label: 'fleet 利用率两层加权：第一层每卡时间平均窗口内每时刻等权，第二层每卡等权空间加权，结果等于总 busy GPU 时间除以总可用；代入推理 1024 卡昼 0.5 夜 0.1 训练 3072 卡全天 0.85，昼 busy 37478.4 夜 32563.2 合计 70041.6 除以 98304 得 0.7125；节点等权反例 A 8 卡 0.9 B 4 卡 0.1 按节点 0.5 按卡 0.6333 低估 0.1333；忙不等于有效' }).svg();
}

/* ============================================================
 * 7.3 §4（afterHeading）— 昼夜潮汐：卡归属切换
 * ============================================================ */
function tidalSwitch() {
  const UID = 'c7m';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'hot', 'warm', 'sand', 'panel', 'seal', 'ok']));

  body.push(cap(36, 28, '夜里把推理的卡让给训练：白天推理 1024 + 训练 3072，夜间释放 768 卡给训练', { size: 12.5, color: 'var(--ink-soft)' }));

  // 时间轴 08:00 → 次日 08:00
  body.push(cap(225, 62, '昼 12h', { size: 9, anchor: 'middle' }));
  body.push(cap(515, 62, '夜 12h', { size: 9, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="68" width="290" height="10" rx="5"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.1" x="370" y="68" width="290" height="10" rx="5" fill="url(#${UID}-hot)"/>`);
  body.push(`<line class="dia-edge strong" x1="80" y1="86" x2="660" y2="86"/>`);
  [[80, '08:00'], [370, '20:00'], [660, '08:00']].forEach(([x, lab]) => {
    body.push(`<line class="dia-edge" x1="${x}" y1="81" x2="${x}" y2="91"/>`);
    body.push(cap(x, 104, lab, { mono: true, size: 8.5, anchor: 'middle' }));
  });

  // 卡归属（unit 0.15 px/卡）
  body.push(cap(36, 126, '卡归属（fleet 4096 = 推理 1024 + 训练 3072）：', { size: 9.5 }));
  body.push(`<rect x="52" y="136" width="154" height="20" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect x="206" y="136" width="460" height="20" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
  body.push(cap(129, 150, '推理 1024', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(436, 150, '训练 3072', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(129, 172, '利用率 0.5', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(cap(436, 172, '利用率 0.85', { mono: true, size: 8, anchor: 'middle', color: 'var(--ink-faint)' }));
  body.push(`<rect x="52" y="196" width="38" height="20" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.3" x="90" y="196" width="576" height="20" rx="3" fill="url(#${UID}-warm)"/>`);
  body.push(cap(71, 232, '推理 256（利用率升到 0.4）', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(378, 232, '训练 3840（利用率 0.85）', { mono: true, size: 8, anchor: 'middle' }));
  const rel = 'M206 156 C260 176 128 178 128 196';
  body.push(`<path class="dia-edge dash" d="${rel}" style="stroke:var(--seal)"/>`);
  body.push(arrowHead(128, 196, 0, 1));
  body.push(easePulse(rel, 0.4, 1.6));
  body.push(cap(300, 190, '夜间释放 768 卡', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(cap(36, 256, '推理侧总量不变：夜 1024×0.1×12 = 1228.8 GPU·h = 集中到 256 卡后 256×0.4×12 —— 收益全来自训练侧新增', { size: 9 }));
  body.push(cap(36, 274, '训练侧新增 ΔB = 768×0.85×12 = 7833.6 GPU·h/天（式 4）；前提是剩余推理卡接得住负载、训练队列有活填满窗口', { size: 9 }));

  // 两种粒度
  body.push(dualCard(UID, 'ok', 36, 290, 316, 92, '单机混部（Koordinator）', '在线离线同卡共存，软隔离', '免迁移', '但要付干扰隔离成本（7.2）'));
  body.push(cap(52, 348, '不切卡归属 → 没有切换开销', { size: 8.5 }));
  body.push(cap(52, 366, '适合：切换频繁、空闲窗口短', { size: 8.5, color: 'var(--seal-deep)' }));
  body.push(dualCard(UID, 'sand', 368, 290, 316, 92, '整机潮汐（Katalyst）', '整机独占：一节点只跑一边', '无干扰', '付迁移成本（§5）'));
  body.push(cap(384, 348, 'TideNodePool：HPA/CronHPA 夜间释放节点', { size: 8.5 }));
  body.push(cap(384, 366, '适合：干扰敏感、SLO 严的在线负载', { size: 8.5, color: 'var(--seal-deep)' }));

  body.push(callout(36, 398, 648, ['「训推共调度」是集群间配额调整（平台层），不是单引擎内混跑训推（那是 RL rollout，inference 9.3 / training 8.5）'], { h: 26 }));
  body.push(cap(36, 442, 'ASI SpotGPU 是一手实例：HP/LP 两级 + Standby + 抢占成本感知，分配率 68%→93%，午夜空闲 standby 峰值约 10000 GPU-hours', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 458, body, { label: '昼夜潮汐卡归属切换：时间轴昼 08 到 20 夜 20 到 08，白天推理 1024 卡利用率 0.5 训练 3072 卡 0.85，夜间释放 768 卡推理缩到 256 利用率升到 0.4 训练扩到 3840；推理 busy 总量守恒 1228.8 GPU h，训练侧新增 7833.6；单机混部同卡共存免迁移付干扰成本适合短窗，整机潮汐独占无干扰付迁移成本适合严 SLO' }).svg();
}

/* ============================================================
 * 7.3 §5（afterHeading）— 切换成本三环 + break-even 窗口
 * ============================================================ */
function tidalBreakEven() {
  const UID = 'c7n';
  const body = [];
  body.push(rampDefs(UID, ['sand', 'warm', 'cool', 'hot', 'panel', 'seal', 'ok']));

  body.push(cap(36, 28, '切换要付三环开销：存档停顿 + 排空 + 重载预热 —— 空闲窗口够长才划算', { size: 12.5, color: 'var(--ink-soft)' }));

  body.push(cap(36, 54, '单向开销（式 5，unit 1.5 px/s）：', { size: 9.5 }));
  body.push(`<rect x="36" y="64" width="90" height="22" rx="3" fill="url(#${UID}-sand)" stroke="#c6c0af" stroke-width="0.9"/>`);
  body.push(`<rect x="129" y="64" width="90" height="22" rx="3" fill="url(#${UID}-warm)" stroke="#cbb98d" stroke-width="0.9"/>`);
  body.push(`<rect x="222" y="64" width="360" height="22" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(cap(81, 79, '存档 60s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(174, 79, '排空 60s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(402, 79, '重载 + 预热 240s', { mono: true, size: 8, anchor: 'middle' }));
  body.push(cap(592, 79, '= 360s = 6min', { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
  body.push(cap(36, 106, '昼夜一个往返（夜切训练、晨切回推理）付 720s = 0.2h；768 卡货币化 768×0.2×2 = 307.2 USD/天', { size: 9 }));
  body.push(cap(36, 124, '收益 ΔB = 7833.6 GPU·h/天，往返成本 768×0.2 = 153.6 GPU·h/天 —— 同量纲直接比', { size: 9 }));

  // break-even 数轴 0..30 min
  body.push(cap(36, 152, '命题 2：净收益为正 ⟺ 窗口 H > 720/(3600×0.85) = 0.2353h = 14.1 min', { mono: true, size: 9.5 }));
  const XH = (m) => 80 + 18.667 * m;
  body.push(`<rect class="dia-bar dia-bar-soft" x="80" y="176" width="${XH(14.1) - 80}" height="14" rx="3" opacity="0.5"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="${XH(14.1)}" y="176" width="${640 - XH(14.1)}" height="14" rx="3" fill="url(#${UID}-ok)"/>`);
  body.push(`<line class="dia-edge strong" x1="80" y1="196" x2="640" y2="196"/>`);
  [[0, '0'], [10, '10'], [20, '20'], [30, '30']].forEach(([m, lab]) => {
    body.push(`<line class="dia-edge" x1="${XH(m)}" y1="191" x2="${XH(m)}" y2="201"/>`);
    body.push(cap(XH(m), 214, lab, { mono: true, size: 8, anchor: 'middle' }));
  });
  body.push(cap(360, 228, '夜间空闲窗口 H（min）', { size: 8.5, anchor: 'middle' }));
  body.push(`<line class="dia-edge dash" x1="${XH(14.1)}" y1="166" x2="${XH(14.1)}" y2="201" style="stroke:var(--seal)"/>`);
  body.push(cap(XH(14.1), 162, 'break-even 14.1min', { mono: true, size: 8.5, anchor: 'middle', color: 'var(--seal-deep)' }));
  body.push(`<circle cx="${XH(10)}" cy="183" r="3.4" fill="var(--ink-faint)"/>`);
  body.push(cap(XH(10), 172, '10min 短谷', { size: 7.5, anchor: 'middle' }));
  body.push(cap(150, 187, '开销吃掉收益', { size: 7.5, anchor: 'middle' }));
  body.push(cap(490, 187, '本章夜窗 12h ≫ 14.1min，划算', { size: 8, anchor: 'middle', color: 'var(--seal-deep)' }));

  // 计划切换 vs 意外故障
  body.push(rampCard(UID, 'ok', 36, 244, 316, 100));
  body.push(cap(52, 264, '计划切换（潮汐）', { size: 10, weight: '650' }));
  body.push(cap(52, 286, '先触发 checkpoint 再停作业', { size: 8.5 }));
  body.push(cap(52, 304, '丢失工作约零，只付存档停顿', { size: 8.5 }));
  body.push(cap(52, 326, '比故障恢复低一个量级 —— 计划性重分配的优势', { size: 8.3, color: 'var(--seal-deep)' }));
  body.push(rampCard(UID, 'hot', 368, 244, 316, 100));
  body.push(cap(384, 264, '意外故障（training 7.4）', { size: 10, weight: '650' }));
  body.push(cap(384, 286, '来不及存档：付上次存档以来的丢失工作', { size: 8.5 }));
  body.push(cap(384, 304, '还要付重启 R（六环分解见 3.4）', { size: 8.5 }));
  body.push(cap(384, 326, '两者成本结构不同，不可混算', { size: 8.3, color: 'var(--seal-deep)' }));

  body.push(callout(36, 360, 648, ['这是 GPU·时间的上界判据：忽略 SLO 风险与工程成本；真实决策还要加这两项（§7 的 K）。短谷不该切，改用单机混部'], { h: 26 }));
  body.push(cap(36, 404, '排空 grace 取 inference 8.5 官方披露 1 min；重载预热见 5.2 冷启动分解与 3.2 弹性 rendezvous（教学取值 60/60/240 s）', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 420, body, { label: '潮汐切换成本三环：存档停顿 60 秒加排空 60 秒加重载预热 240 秒等于单向 360 秒 6 分钟，昼夜往返 720 秒 0.2 小时，768 卡货币化 307.2 USD 每天；命题 2 break-even 窗口 H 大于 720 除 3600 乘 0.85 等于 0.2353 小时 14.1 分钟，本章夜窗 12 小时远大于它划算，10 分钟短谷开销吃掉收益不该切；计划切换先存档丢失约零，意外故障付丢失工作加重启不可混算' }).svg();
}

/* ============================================================
 * 7.3 §6（afterHeading，新增）— 回收的资源喂谁：按抢占成本排序
 * ============================================================ */
function reclaimFeeding() {
  const UID = 'c7t';
  const body = [];
  body.push(rampDefs(UID, ['ok', 'sand', 'warm', 'hot', 'cool', 'panel', 'seal']));

  body.push(cap(36, 28, '回收的资源随时会被在线收回：喂给「被抢了也不心疼」的作业，超卖才可持续', { size: 12.5, color: 'var(--ink-soft)' }));
  body.push(cap(36, 52, '抢占成本 = 上次存档以来的丢失工作 + 重启；按这个成本排序填充：', { size: 9.5 }));

  const rows = [
    ['ok', '无状态、可重跑', '极低', 0.08, 'batch / free', '重跑即可，没有进度损失'],
    ['cool', '频繁 checkpoint、可续训', '低', 0.25, 'batch（短期）', '被收回只丢少量进度（≤ 半个存档间隔）'],
    ['warm', '长存档间隔、重启贵', '高', 0.72, 'mid（长期）或不超卖', '反复被抢会反复丢进度，间隔越长损失越大'],
    ['hot', '在线 SLO 敏感', '不可抢占', 1.0, 'prod（独占）', '不参与 reclaim'],
  ];
  rows.forEach(([k, name, cost, frac, tier, why], i) => {
    const y = 64 + i * 52;
    body.push(rampCard(UID, k, 36, y, 648, 44, 8));
    body.push(`<text class="dia-title" x="52" y="${y + 18}" font-size="10.5">${name}</text>`);
    body.push(cap(52, y + 35, why, { size: 8.2, color: 'var(--ink-faint)' }));
    body.push(`<rect class="dia-bar dia-bar-soft" x="330" y="${y + 12}" width="120" height="10" rx="3"/>`);
    body.push(`<rect class="sig-bar" style="--i:${(i * 0.2).toFixed(2)}" x="330" y="${y + 12}" width="${120 * frac}" height="10" rx="3" fill="${i >= 2 ? 'var(--seal)' : '#aebcd2'}"/>`);
    body.push(cap(330, y + 36, `抢占成本：${cost}`, { size: 8.2, color: i >= 2 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(668, y + 24, tier, { size: 9.5, anchor: 'end', mono: true, weight: '650', color: i === 3 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
  });

  // 一手证据
  body.push(dualCard(UID, 'cool', 36, 288, 316, 66, 'ASI SpotGPU', 'HP/LP 两级 + Standby + 抢占成本感知', '68%→93%', '超卖按成本排序'));
  body.push(dualCard(UID, 'sand', 368, 288, 316, 66, 'Borg（EuroSys 15）', '约 20% 工作负载跑在 reclaimed 上', '+20-30%', '分池部署要多买的机器'));

  body.push(callout(36, 370, 648, [
    '核心论断：reclaim 优先喂 checkpoint-friendly 的离线作业；把重启贵的作业放 batch 层，会被反复收回、反复丢进度',
    '结果是利用率没提、吞吐反降 —— 平台实现就是 koord-prod/mid/batch/free 四档与 QoS 五类（7.1）',
  ], { h: 42 }));
  return scene(720, 428, body, { label: '回收资源按抢占成本排序填充：无状态可重跑成本极低给 batch 或 free，频繁 checkpoint 可续训成本低给 batch 短期，长存档间隔重启贵成本高给 mid 长期或不超卖，在线 SLO 敏感不可抢占给 prod 独占；抢占成本等于上次存档以来丢失工作加重启；ASI SpotGPU 抢占成本感知分配率 68 到 93，Borg 约 20% 负载跑 reclaimed 分池要多 20 到 30% 机器' }).svg();
}

/* ============================================================
 * 7.3 §7（afterHeading）— 潮汐 ROI：边际算法与两种高估
 * ============================================================ */
function tidalRoiMarginal() {
  const UID = 'c7o';
  const body = [];
  const nodes = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'seal', 'hot', 'panel', 'sand']));

  body.push(cap(36, 28, '新增的训练工作按训练卡的利用率估值，不按 fleet 平均 —— 省 18432、净 16124.8 USD/天', { size: 12.5, color: 'var(--ink-soft)' }));

  const dB = node({ id: 'dB', x: 36, y: 52, w: 180, h: 54, role: 'data', title: '新增训练 busy', sub: 'ΔB = 7833.6 GPU·h/天（§5）', titleSize: 10, subSize: 7.5 });
  const rental = node({ id: 'rental', x: 252, y: 52, w: 180, h: 54, role: 'proj', title: '反事实：专用训练 fleet', sub: '7833.6/0.85 = 9216 GPU·h = 384 卡', titleSize: 10, subSize: 7 });
  const save = node({ id: 'save', x: 468, y: 52, w: 216, h: 54, role: 'attn', title: '省下的租赁 = 18432', sub: '9216×2 USD/天（式 7，时价 2）', titleSize: 10, subSize: 7.5 });
  nodes.push(dB, rental, save); body.push(dB.svg, rental.svg, save.svg);
  body.push(edge(dB, rental, { nodes, portFrom: dB.right, portTo: rental.left, pulse: true, dur: 1.1, delay: 0, uid: UID, eid: 'a' }));
  body.push(arrowHead(rental.left[0], rental.left[1], 1, 0));
  body.push(edge(rental, save, { nodes, portFrom: rental.right, portTo: save.left, pulse: true, dur: 1.1, delay: 0.4, uid: UID, eid: 'b' }));
  body.push(arrowHead(save.left[0], save.left[1], 1, 0));
  body.push(cap(36, 126, '净 ROI = 18432 − 切换 307.2 − 工程与干扰 2000 = 16124.8 USD/天；省 384 张专用训练卡（fleet 4096 不变，复用不是缩容）', { size: 9.5, color: 'var(--seal-deep)' }));

  // 三种算法对比条（unit 0.02 px/USD；注记在条下方，避免压条）
  body.push(rampCard(UID, 'panel', 36, 140, 648, 150));
  body.push(cap(52, 160, '同一份新增工作，三种算法给出三个「节省」：', { size: 10, weight: '650' }));
  const bars3 = [
    ['边际（本章）', 18432, 'url(#c7o-seal)', '按训练卡 0.85 估，与 §5 收益一致', 0.2],
    ['误用 fleet 平均', 19777.1, '#c9c4b8', '按 0.7921875 除 → 高估 1345.1（7.30%）', 0.35],
    ['误用总需求', 21989, '#c9c4b8', '把 D+ΔB 当固定需求 → 同样高估', 0.5],
  ];
  bars3.forEach(([lab, v, fill, note, i], idx) => {
    const y = 176 + idx * 38;
    body.push(cap(170, y + 11, lab, { size: 8.8, anchor: 'end', color: idx === 0 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(`<rect class="sig-bar" style="--i:${i}" x="180" y="${y}" width="${v * 0.02}" height="14" rx="3" fill="${fill}"/>`);
    body.push(cap(180 + v * 0.02 + 8, y + 11, `${v}`, { mono: true, size: 8.8, weight: '650', color: idx === 0 ? 'var(--seal-deep)' : 'var(--ink-soft)' }));
    body.push(cap(180, y + 27, note, { size: 8.2, color: 'var(--ink-faint)' }));
  });

  body.push(callout(36, 306, 648, [
    '为什么高估：潮汐改的是 workload mix（卡从低利用率推理挪到高利用率训练），式 (6)「同构、同需求」的前提已破',
    '误用 fleet 平均时，新增工作既被算成额外服务又被算成节省（双重计）；纯训练工作还被含低利用率推理的平均值估值',
  ], { h: 42 }));
  body.push(cap(36, 368, '式 (6)：同构 fleet 固定需求下 C(ū) = D·u_P/ū —— 利用率越高、所需卡越少、成本越低（inference 9.1 式 (12) 的改写）', { size: 9 }));
  body.push(cap(36, 386, '三条路径：混部（reclaim，付干扰 SLO 损失 7.2）/ 共享（MIG/time-slicing/MPS 1.2，付碎片）/ 弹性（5.2，付冷启动 + 冗余 quota）', { size: 9 }));
  body.push(cap(36, 404, '共享可能造碎片：FGD 6200+ 仿真里数百 GPU 凑不出整卡，FGD 减未分配至多 49%；ASI 整卡为主碎片可忽略 —— 取决于 workload 形态', { size: 9, color: 'var(--ink-faint)' }));
  body.push(cap(36, 422, '企业披露的利用率不能直接换算省卡：「23%→60%」含 CPU/GPU 混合与 workload 增长，不是固定需求下的纯利用率提升', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 438, body, { label: '潮汐 ROI 边际算法：新增训练 busy 7833.6 GPU h 每天除以训练利用率 0.85 得反事实专用 fleet 租赁 9216 GPU h 等于 384 卡，乘时价 2 得日节省 18432 USD，减切换 307.2 减工程与干扰 2000 得净 16124.8；三种算法对比条边际 18432 误用 fleet 平均 19777.1 高估 1345.1 即 7.30% 误用总需求 21989 同样高估；潮汐改 workload mix 式 6 同构同需求前提已破' }).svg();
}

/* ============================================================
 * 7.3 §8（afterHeading）— headroom 四项必要空闲
 * ============================================================ */
function headroomFourItems() {
  const UID = 'c7p';
  const body = [];
  body.push(rampDefs(UID, ['cool', 'warm', 'sand', 'ok', 'panel', 'seal', 'hot']));

  body.push(cap(36, 28, '利用率不能压到 100%：有一部分空闲是买 SLO 与可用性的，压掉它就违约', { size: 12.5, color: 'var(--ink-soft)' }));

  const items = [
    ['cool', 36, 52, '排队余量', '买 SLO 尾延迟', 'ρ_P = 0.72 → 留 28%', 'attainment 上界 0.722 比均值 0.877 紧'],
    ['warm', 368, 52, '冗余 quota', '买流量摆动 + 故障落点', 'u_quota ≤ 0.8 → 留 ≥25%', '超 0.8 不做 scale-in（inference 8.5 §5）'],
    ['sand', 36, 148, '故障备机', '买坏卡替换、恢复 SLO', '备机池容量（8.2）', '期望占用是均值，SLO 要的是尾'],
    ['ok', 368, 148, '潮汐缓冲', '买切换不切满、回切有库存', 'reserve offline 25%/online 10%', 'Katalyst 教程示例，回切要有卡可用'],
  ];
  items.forEach(([k, x, y, name, buys, anchor, note]) => {
    body.push(rampCard(UID, k, x, y, 316, 84));
    body.push(`<text class="dia-title" x="${x + 16}" y="${y + 22}" font-size="12">${name}</text>`);
    body.push(cap(x + 300, y + 22, buys, { size: 8.5, anchor: 'end', color: 'var(--ink-faint)' }));
    body.push(cap(x + 16, y + 44, anchor, { mono: true, size: 9, color: 'var(--seal-deep)', weight: '650' }));
    body.push(cap(x + 16, y + 64, note, { size: 8.3 }));
  });

  // 容量构成（示意）
  body.push(cap(36, 254, '一块 fleet 容量分三段（示意）：', { size: 9.5 }));
  body.push(`<rect x="36" y="264" width="324" height="22" rx="3" fill="url(#${UID}-cool)" stroke="#aebcd2" stroke-width="0.9"/>`);
  body.push(`<rect class="sig-bar" style="--i:0.2" x="360" y="264" width="194" height="22" rx="3" fill="url(#${UID}-seal)"/>`);
  body.push(`<rect class="dia-mx-off" x="554" y="264" width="130" height="22" rx="3"/>`);
  body.push(cap(198, 279, '有效推进', { size: 8.5, anchor: 'middle' }));
  body.push(cap(457, 279, '必要空闲（留住）', { size: 8.5, anchor: 'middle', color: 'var(--paper-raised)' }));
  body.push(cap(619, 302, '浪费空闲（压到零）', { size: 8.5, anchor: 'middle' }));
  body.push(cap(36, 302, '必要空闲不可 reclaim；浪费空闲可被混部/潮汐/共享填掉', { size: 8.5, color: 'var(--ink-faint)' }));

  body.push(callout(36, 316, 648, [
    '目标不是把 fleet 平均利用率推到 1（推到 1 就违约 SLO 与可用性），而是把浪费空闲压到零、把必要空闲留住',
    'ASI 明确把 headroom 列为「高需求 ≠ 高有效利用率」的原因之一：它是结构性必要空闲，不是调度失误',
  ], { h: 42 }));
  body.push(cap(36, 378, '边界：fleet 级容量聚合（多作业峰值叠加 vs 统计复用）、TCO 分解与采购决策归 8.3；备机池容量与恢复 SLO 归 8.2', { size: 9, color: 'var(--ink-faint)' }));
  return scene(720, 394, body, { label: '容量 headroom 四项必要空闲：排队余量买 SLO 尾延迟 ρ_P 0.72 留 28% attainment 上界 0.722 比均值 0.877 紧，冗余 quota 买流量摆动与故障落点 u_quota 不超 0.8 留至少 25%，故障备机买坏卡替换恢复 SLO，潮汐缓冲买切换不切满回切有库存 reserve offline 25 online 10；容量分有效推进必要空闲浪费空闲三段，目标是压浪费空闲到零留必要空闲不是推到 1' }).svg();
}

/* ============ 注册表 ============ */
export const FIGURES = [
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    replacesBlock: 0,
    title: '在线白天忙、深夜闲：离线把深夜的空闲填起来（收益来自忙时错开）',
    svg: diurnalFill,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 3\. /,
    title: 'Koordinator 五等待遇：在线拿预留份额，离线只拿用剩的（batch 短期 / mid 长期）',
    svg: qosFiveClasses,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 4\. /,
    title: '闲置 60 核打八折 = 48 核给离线：承诺 128 核可超卖，物理用量 68 核不越界',
    svg: reclaimFlow,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 5\. /,
    title: 'Katalyst 对照：超卖比按负载实算（配 2.5 实算 1.54），直接放大节点可分配量',
    svg: katalystContrast,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 6\. /,
    title: '在线优先是四级让渡：水位内安心吃 → 缩离线核 → 驱逐 → 最后才抢占',
    svg: onlinePriorityLadder,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/01-colocation-architecture',
    afterHeading: /^## 7\. /,
    title: '利用率 20.8%→70.8%（3.4 倍）：六个一手数字各自测什么，不能排排行榜',
    svg: utilizationCaliber,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 0,
    title: '干扰走五条物理通道：cgroup 限可计量的消耗，RDT 限缓存空间与内存带宽',
    svg: interferenceChannels,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 3\. /,
    title: 'CAT 切空间：16 way 分在线 12 / 离线 4，少给 way 反而推高带宽需求',
    svg: catWayConservation,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 1,
    title: 'CAT 定需求、MBA 定供给：要 75 GB/s 只给 40，离线卡在内存带宽',
    svg: catMbaCoupling,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 5\. /,
    title: '同一旋钮两边反向：硬 SLO 下离线 way 上界是 7（不是 4），吞吐封顶 43.75',
    svg: paretoTradeoff,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 6\. /,
    title: 'CPU 水位超了先压离线：在线 8 核全保、12 核时压尽离线也救不了',
    svg: cpuSuppressMemQos,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    afterHeading: /^## 7\. /,
    title: 'GPU 通道三种隔离：MIG 买确定性（搁浅 30%）、time-slicing 买利用率（0.80）',
    svg: gpuSharingInterference,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/02-interference-isolation',
    replacesBlock: 2,
    title: '检测-抑制闭环：CPI/PSI 异常 → 仲裁 → 压离线 → 验证回落（预测式提前一步）',
    svg: detectionSuppressionLoop,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 2\. /,
    title: '同一张卡三个读数：显存 0.9 快满、SM 0.35 很闲、功耗 0.5 没撞墙',
    svg: metricFamilyFleet,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 3\. /,
    title: 'fleet 聚合先时间后空间：卡等权 = busy 占比 0.7125，按节点平均低估 13 个百分点',
    svg: fleetAggregation,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 4\. /,
    title: '夜间释放 768 卡给训练：推理 1024→256、训练 3072→3840，推理 busy 总量不变',
    svg: tidalSwitch,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 5\. /,
    title: '切换付三环开销 360s：空闲窗口超过 14.1 min 才划算，短谷改用单机混部',
    svg: tidalBreakEven,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 6\. /,
    title: '回收的资源喂谁：按抢占成本排序，checkpoint-friendly 的离线作业优先',
    svg: reclaimFeeding,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 7\. /,
    title: '潮汐 ROI 按边际算：省 18432 / 净 16124.8 USD/天，按 fleet 平均除会高估 7.30%',
    svg: tidalRoiMarginal,
  },
  {
    dim: 'cluster',
    slug: '07-colocation/03-utilization-tidal-scheduling',
    afterHeading: /^## 8\. /,
    title: 'headroom 四项必要空闲：排队 28% + 冗余 25% + 备机 + 潮汐缓冲，压的是浪费空闲',
    svg: headroomFourItems,
  },
];